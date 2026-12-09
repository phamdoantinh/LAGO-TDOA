# LAGO-TDoA: Learning-Assisted Geometric Optimization with Online Calibration

Định vị UWB TDoA trong nhà trên bộ dữ liệu **RACKS** (train + validation, 13 076 packet) và **RACKS2** (test, 6 888 packet).
Hệ thống gồm 4 khối nối tiếp; 3 biến thể (`lago`, `sia`, `sia_cnnae`) chỉ khác nhau ở **Block 1 (prior network)** và dùng chung Block 2–4, dữ liệu, fold và validation view (`S`, `D`, `O`).

## 1. Pipeline & Ba biến thể

| Block | Chức năng | Có train không |
|---|---|---|
| Tiền xử lý | Gói thô → packet (15 anchor chung), TDoA cổ điển, nhãn từ `gt.csv` | không |
| 1. Prior network | CIR + `p_TDoA` → ước lượng `mu` (hiệu chỉnh `p_TDoA`) | có (P1: anchor dropout + offset ngẫu nhiên) |
| 2. Link network | CIR + trạng thái sync + công suất từng link → bias `b` và độ bất định `sigma` | có |
| 3. Window solver | Damped Gauss-Newton trên `K = 32` packet gần nhất, vận tốc hằng, Huber `0.25`, prior `kappa = 0.1` | không |
| 4. Calibration | Tự hiệu chuẩn offset từng anchor online, không dùng ground truth, cập nhật mỗi 32 packet | không |

| Variant | Mã hóa CIR | Encoder layers | Temporal | Inference | Thư mục kết quả |
|---|---|---|---|---|---|
| `lago` | Linear `150→64` | 4 | Causal Transformer (cửa sổ 16) | cửa sổ 16 | `runs/` |
| `sia` | Linear `150→64` | 4 | SIA-LSTM (suy giảm theo `dt`) | `stream` / `window` | `runs_sia/` |
| `sia_cnnae` | 1D-CNN autoencoder | 1 | SIA-LSTM | `stream` / `window` | `runs_sia_cnnae/` |

## 2. Cấu trúc thư mục

```text
LAGO-TDOA/
├── lago.py                            # CLI chính: prepare | run | inspect | plot | compare
├── run_all.sh                         # Chạy trọn bộ: prepare -> 3 variant -> plot -> compare
├── requirements.txt
├── lago_pkg/                          # Thư viện lõi (data, models, training, fusion, evaluation)
│   ├── config.py                      # Hằng số ENC / PRIOR / Q / LAGO, VARIANTS, apply_variant
│   ├── paths.py                       # Đường dẫn P.out / P.cache, log()
│   ├── cli.py                         # Định tuyến lệnh CLI
│   ├── data/                          # raw, tdoa, prepare, cache, splits, views
│   ├── models/                        # prior (3 variant), cir_encoder, sia_lstm, link, common
│   ├── training/                      # prior_windowed, prior_streaming, train_prior, train_link, pipeline
│   ├── fusion/                        # solver (Block 3), fuser (Block 3 + 4)
│   ├── evaluation/                    # metrics, report, plots, compare
│   └── commands/                      # run, inspect_packet
├── baselines/                         # Tái lập các paper đối chiếu (dùng chung cache/)
│   └── coppens2026/                   # Coppens et al. (IEEE TWC 2026, Config 9)
│       ├── model.py                   # TDoACorrector (per-CIR, fixed order, spatial PE)
│       ├── train.py                   # Train standalone (30 s blocked val) & theo 5 fold / Aug9 / Aug17
│       └── reference.py               # Số liệu công bố từ paper
├── experiments/                       # Bộ thực nghiệm phản biện & ablation (chia nhỏ theo chủ đề)
│   ├── PROTOCOL.md                    # Quy tắc đánh giá & danh mục module
│   ├── runner.py                      # Điều phối chạy toàn bộ hoặc từng bài (--exp)
│   ├── common/                        # context, fuser_eval, kalman, stats, train_helpers, report
│   ├── sanity_and_audit.py            # Kiểm tra split, leakage, sha256, khớp kết quả official
│   ├── link_uncertainty.py            # Đánh giá sigma_hat của LinkNet (Spearman, quantile, NLL)
│   ├── fusion_ablation.py             # Ablation bias vs sigma-weight vs normalization vs calibration
│   ├── prior_weak_direction.py        # Schur complement, hướng yếu, thử dịch mu, kappa=0
│   ├── online_calibration.py          # Tracking offset (static/step/drift) & so với hằng số tĩnh
│   ├── augmentation_ablation.py       # NoAug (1) vs Dropout P0 (9) vs P1 (17)
│   ├── single_packet_bench.py         # Prior-1pkt / LAGO-1pkt (K=1) / LAGO-1pkt + KF
│   ├── component_ladder.py            # Bậc tiến hóa: P0 -> P1 -> L1 -> L2 -> LAGO -> LAGO+Aux
│   ├── temporal_evidence.py           # Can thiệp lịch sử lúc infer & độ dài cửa sổ (1, 4, 8, 16)
│   ├── chunk_sensitivity.py           # Độ nhạy (chunk x chunks_per_step)
│   ├── seed_stability.py              # Biến thiên theo random seed (prior + LinkNet)
│   ├── baseline_comparison.py         # So với Coppens2026 (+KF, +Aug9/17, +Blocks 3-4, bootstrap)
│   └── spatial_breakdown.py           # Phân rã lỗi 3D / XY / Z theo vùng West / Middle / East
├── compare/                           # Bảng & biểu đồ so sánh các variant (compare.py)
├── runs/plots/                        # Biểu đồ huấn luyện và đánh giá của variant `lago`
├── cache/                             # (gitignored) Tensor chuẩn bị từ prepare + views.npz
├── exp_runs/                          # (gitignored) Kết quả JSON, trọng số và REPORT.md của experiments/ & baselines/
└── future_work/firmware/              # Firmware STM32 / ESP32 thu thập dữ liệu phần cứng
```

## 3. Hướng dẫn chạy

### 3.1 Cài đặt và chạy pipeline chính (`lago_pkg`)

```bash
pip install -r requirements.txt

# Kiểm tra nhanh toàn bộ pipeline (2 fold x 2 epoch -> runs*_smoke/, compare_smoke/)
./run_all.sh <thư mục dữ liệu> --smoke

# Chạy đầy đủ cả 3 variant (5 fold x 350 epoch)
./run_all.sh <thư mục dữ liệu>
```

Hoặc chạy từng lệnh riêng lẻ:

```bash
python3 lago.py prepare --raw <thư mục dữ liệu>             # tạo cache/ (chạy 1 lần)
python3 lago.py run --variant lago                         # lago | sia | sia_cnnae
python3 lago.py plot --variant lago                        # vẽ lại biểu đồ -> runs/plots/
python3 lago.py compare                                    # so sánh các variant -> compare/
python3 lago.py inspect --variant lago --set RACKS --packet 5918
```

### 3.2 Chạy tái lập paper baseline (`baselines/coppens2026`)

Yêu cầu đã có `cache/` từ bước `prepare`:

```bash
python3 -m baselines.coppens2026.train --smoke             # kiểm tra nhanh (2 seed, 2 epoch)
python3 -m baselines.coppens2026.train                     # chạy thật 5 seed x 350 epoch -> exp_runs/baselines/coppens2026/standalone/
```

### 3.3 Chạy toàn bộ hoặc từng experiment (`experiments/`)

Yêu cầu đã có `cache/` và `runs/` của variant cần đánh giá:

```bash
# Kiểm tra nhanh toàn bộ 13 thí nghiệm (2 fold x 2 epoch -> exp_runs/lago_smoke/)
python3 -m experiments.runner --smoke

# Chạy đầy đủ toàn bộ 13 thí nghiệm (5 fold x 350 epoch -> exp_runs/lago/REPORT.md)
python3 -m experiments.runner --variant lago

# Chạy một hoặc nhiều thí nghiệm cụ thể (thêm --force để chạy lại nếu đã có file .json)
python3 -m experiments.runner --exp link_uncertainty fusion_ablation
python3 -m experiments.runner --exp baseline_comparison --force
```

Chạy trực tiếp từng file module riêng lẻ (in bảng kết quả ra terminal):

| Lệnh chạy lẻ | Nội dung thực nghiệm | Ghi chú phụ thuộc |
|---|---|---|
| `python3 -m experiments.sanity_and_audit` | Kiểm tra split, leakage, sha256, đối chiếu `runs/` | `cache/`, `runs/` |
| `python3 -m experiments.link_uncertainty` | Độ tin cậy $\hat{\sigma}$ của LinkNet (Pearson, Spearman, quantile bins, NLL) | `runs/` |
| `python3 -m experiments.fusion_ablation` | Tác dụng của bias, $\hat{\sigma}$-weighting, chuẩn hóa trọng số và calibration | `runs/` |
| `python3 -m experiments.prior_weak_direction` | Schur complement, tỷ trọng prior theo hướng yếu, thử dịch $\mu$, $\kappa = 0$ | `runs/` |
| `python3 -m experiments.online_calibration` | Bám theo offset (`static`/`step`/`drift`) và so với hằng số tĩnh tập train | `runs/` |
| `python3 -m experiments.augmentation_ablation` | So sánh `NoAug` (1) vs `P0` dropout (9) vs `P1` dropout+offset (17) | Train lại `NoAug`, `P0` |
| `python3 -m experiments.single_packet_bench` | `Prior-1pkt`, `LAGO-1pkt` ($K=1$) và `LAGO-1pkt + KF` | Train lại prior `window=1` |
| `python3 -m experiments.component_ladder` | Thang thành phần `P0 → P1 → L1 → L2 → LAGO → LAGO+Aux` | Tự gọi `P0` nếu chưa có |
| `python3 -m experiments.temporal_evidence` | Phá lịch sử lúc infer (`trunc1..8`, `static`, `foreign`) & train `window=4, 8` | Tự gọi `window=1` nếu chưa có |
| `python3 -m experiments.chunk_sensitivity` | Độ nhạy cặp `(chunk × chunks_per_step)`: `12x32`, `48x8`, `24x8`, `24x32` | Train lại 4 cấu hình |
| `python3 -m experiments.seed_stability` | Đo biến thiên theo random seed (`100+f`, `200+f`) cho Prior + LinkNet | Train lại 2 seed phụ |
| `python3 -m experiments.baseline_comparison` | So `LAGO` với `Coppens2026` (+KF, +Aug9/17, +Blocks 2–4, block bootstrap) | Tự train `coppens2026` nếu thiếu |
| `python3 -m experiments.spatial_breakdown` | Tách sai số 3D / XY / Z theo vùng (`west`, `middle`, `east`) trên `RACKS2` | Dùng output của ladder/1pkt/c9 |

Mỗi lệnh trên hỗ trợ thêm cờ `--variant <lago|sia|sia_cnnae>` và `--smoke`.

---

## 4. Kết quả sơ bộ & Biểu đồ

### 4.1 Dữ liệu đầu vào (từ `lago.py prepare`)

| Tập dữ liệu | Số packet (GT trong 50 ms) | Số anchor TB / packet | Master anchor | MAE TDoA cổ điển (3D) |
|---|---|---|---|---|
| `RACKS` (train + val) | 13 076 | 6.21 | `0x9CD3` | 1.416 m |
| `RACKS2` (test) | 6 888 | 4.92 | `0x1578` | 1.660 m |

Tập anchor chung: 15 anchor. `RACKS` có thêm 2 anchor phụ; `RACKS2` có thêm 6 anchor phụ.

### 4.2 So sánh 3 biến thể (`lago`, `sia`, `sia_cnnae`)

Kết quả trên `RACKS` validation (5 fold thời gian liên tục, MAE 3D, m; `J` là trung bình 3 góc nhìn `S`, `D`, `O`) và `RACKS2` (test):

| Variant | `J` validation | `S` | `D` | `O` | RACKS2 (TB ± std 5 model) | RACKS2 (gộp 5 model) |
|---|---|---|---|---|---|---|
| `lago` | 0.2445 | 0.1947 | 0.2394 | 0.2995 | 0.2918 ± 0.0049 | 0.2873 |
| `sia` (`stream`) | **0.2430** | 0.1938 | 0.2389 | 0.2962 | **0.2769 ± 0.0135** | **0.2702** |
| `sia_cnnae` (`stream`) | 0.2454 | 0.1959 | 0.2444 | 0.2961 | 0.2978 ± 0.0250 | 0.2897 |

![So sánh MAE validation và RACKS2 giữa các variant](compare/compare_mae.png)
![So sánh đường cong loss của prior giữa các variant](compare/compare_loss.png)

*(Ghi chú: Hai biểu đồ trong `compare/` được sinh trước khi đổi nhãn `g3` → `lago` trong tiêu đề cột.)*

### 4.3 Biểu đồ chi tiết của variant `lago` (`runs/plots/`)

![Validation MAE theo fold và view của LAGO](runs/plots/validation_mae.png)
![RACKS2 MAE theo model và theo nhóm của LAGO](runs/plots/racks2_mae.png)
![Training loss và validation MSE của PriorNet qua 5 fold](runs/plots/prior_loss_all_folds.png)
![Training NLL và validation MAE của LinkNet qua 5 fold](runs/plots/link_loss.png)

### 4.4 Kết quả bộ thí nghiệm `experiments/` cho `lago` (5 fold × 350 epoch)

Trích từ [exp_runs/lago/REPORT.md](file:///home/mpeclab/Downloads/LAGO-TDOA/exp_runs/lago/REPORT.md) (chạy hoàn tất trên RTX 5070 Ti trong 3.43 giờ, không lỗi):

- **Tính tái lập & ổn định theo seed (`sanity_and_audit`, `seed_stability`):**
  - Tái lập kết quả `runs/` chính thức sai khác `J` = `3.6e-09`, `RACKS2` = `1.0e-06 m`.
  - Độ lệch chuẩn theo seed (`0`, `100`, `200`) của `J` là `0.0113 m` (prior) và `0.0083 m` (LAGO); MAE `RACKS2` đạt `0.292 m` ở cả 3 seed.

- **Thang thành phần (`component_ladder`, MAE 3D, m):**

| Bậc | `(K, κ)` | `J` validation | `RACKS2` (TB ± SD) | `RACKS2` Ensemble | CEP90 |
|---|---|---|---|---|---|
| `P0` (Prior-Dropout) | – | 0.357 | 0.398 ± 0.020 | 0.372 | 0.807 |
| `P1` (Prior-Aug) | – | 0.337 | 0.370 ± 0.023 | 0.336 | 0.751 |
| `L1` (+WindowSolver) | `32, 1` | 0.285 | 0.314 ± 0.013 | 0.306 | 0.599 |
| `L2` (+LinkNet) | `32, 0.3` | 0.252 | 0.328 ± 0.014 | 0.321 | 0.614 |
| `LAGO` (Blocks 1–4) | `32, 0.1` | **0.245** | **0.292 ± 0.005** | **0.287** | **0.544** |
| `LAGO+Aux` (thêm 6 anchor phụ trên RACKS2) | `32, 0.1` | – | 0.211 ± 0.009 | 0.209 | 0.384 |

- **Augmentation & bằng chứng thời gian (`augmentation_ablation`, `single_packet_bench`, `temporal_evidence`):**
  - Prior `J`: `NoAug` `1.110` → `P0` `0.357` → `P1` `0.337` (`P0 - NoAug = -0.7531 ± 0.2618`, tốt hơn 5/5 fold).
  - Rút ngắn cửa sổ lúc train lại: `window=1` (`0.447`) → `4` (`0.386`) → `8` (`0.347`) → `16` (`0.337`); mọi mức ngắn hơn đều kém hơn `16` trên 5/5 fold.
  - Làm mượt 1 gói: `Prior-1pkt` (`J 0.447`) → `LAGO-1pkt` (`0.378`) → `LAGO-1pkt + KF` (`0.278`, `RACKS2 0.319 m`).

- **Vai trò các khối 2–4 (`link_uncertainty`, `fusion_ablation`, `prior_weak_direction`, `online_calibration`):**
  - `LinkNet`: Spearman(`|resid|`, $\hat{\sigma}$) đạt `0.336` (validation) và `0.276` (`RACKS2` với hằng số Block 4); độ phủ $\pm 1\hat{\sigma}$ / $\pm 2\hat{\sigma}$ trên validation là `0.735` / `0.944`.
  - `fusion_ablation`: dùng cả `bias` và `weight` cùng `calibration` (`J 0.245`) tốt hơn nhất quán 5/5 fold so với bỏ một trong hai hoặc bỏ cả hai (`0.338`).
  - `prior_weak_direction`: ở nhóm 3 anchor trên validation `S`, tỷ trọng prior theo hướng yếu đạt `0.726`; đặt $\kappa = 0$ làm `J` xấu đi `+0.3185 ± 0.2180` (5/5 fold).
  - `online_calibration`: trên `RACKS2`, Block 4 (`0.292 m`) vượt trội việc trừ hằng số tĩnh ước lượng từ tập train (`0.393 m`).

- **So sánh với Coppens et al. (IEEE TWC 2026, Config 9) (`baseline_comparison`):**

| Phương pháp | `J` validation | `RACKS2` (TB ± SD) | `RACKS2` Ensemble | Ghi chú |
|---|---|---|---|---|
| TDoA cổ điển | 1.840 | 1.660 | 1.660 | Baseline hình học |
| TDoA + Kalman filter | 1.258 | 1.150 | 1.150 | `q=1e-4, r=1.2` |
| Coppens2026 standalone (5 seed, block 30 s) | – | 0.523 ± 0.021 | 0.479 | Paper công bố `0.39 m` |
| Config 9 (5 fold) | 0.559 | 0.523 ± 0.025 | 0.464 | Cùng split với LAGO |
| Config 9 + Kalman filter | 0.415 | 0.363 ± 0.024 | 0.325 | `LAGO - Config 9+KF = -0.1703` (5/5 fold) |
| Config 9 + Aug17 (`C9-Aug17`) | 0.427 | 0.423 ± 0.031 | 0.378 | Thêm augmentation như P1 |
| `C9-Aug17` + Blocks 2–4 (`K=32, κ=0.1`) | 0.265 | 0.287 ± 0.013 | 0.280 | Ghép với LinkNet + Solver + Calib của LAGO |
| **LAGO** (Blocks 1–4) | **0.245** | **0.292 ± 0.005** | **0.287** | Kiến trúc đề xuất |
