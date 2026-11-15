# G3 family: g3 / sia / sia_cnnae

Định vị UWB TDoA trong nhà trên bộ dữ liệu RACKS (train + validation) và RACKS2 (test).
Ba biến thể khác nhau ở **block 1 (prior network)**, dùng chung một pipeline; block 2-4, dữ liệu, fold và validation view giống hệt nhau.

## 1. Pipeline

| Block | Việc làm | Có train không |
|---|---|---|
| Tiền xử lý | Gói thô → packet (15 anchor chung), TDoA cổ điển, nhãn từ `gt.csv` | không |
| 1. Prior network | CIR + p_TDoA của các packet → ước lượng mu (hiệu chỉnh p_TDoA) | có (P1: anchor dropout + offset ngẫu nhiên) |
| 2. Link network | CIR + trạng thái sync + công suất của từng link → bias b và sigma | có |
| 3. Window solver | Gauss-Newton trên 32 packet gần nhất, vận tốc không đổi, Huber, prior kappa = 0.1 | không |
| 4. Calibration | Offset từng anchor, online, không cần nhãn, cập nhật mỗi 32 packet | không |

Ground truth chỉ dùng làm nhãn train và để chấm điểm, không bao giờ là đầu vào.

## 2. Ba variant

| variant | mã hóa CIR | encoder layers | temporal | train prior | inference | thư mục ra |
|---|---|---|---|---|---|---|
| `g3` | Linear 150→64 | 4 | transformer, cửa sổ 16 packet | chunk 24 | cửa sổ 16 | `runs/` |
| `sia` | Linear 150→64 | 4 | SIA-LSTM (state suy giảm theo khoảng cách thời gian) | chunk 24 + burn-in, truncated BPTT | `--infer stream` (mặc định) hoặc `window` | `runs_sia/` |
| `sia_cnnae` | CNN autoencoder (pretrain + recon loss) | 1 | SIA-LSTM | như `sia` | như `sia` | `runs_sia_cnnae/` |

## 3. Cách chạy

```bash
pip install -r requirements.txt
./run_all.sh <thư mục dữ liệu> --smoke    # kiểm tra pipeline (2 fold x 2 epoch, ra thư mục *_smoke)
./run_all.sh <thư mục dữ liệu>            # chạy thật: 5 fold x 350 epoch x 3 variant
```

`<thư mục dữ liệu>` là thư mục chứa `RACKS/` và `RACKS2/` (mỗi thư mục có `processed_full.csv`, `gt.csv`; `RACKS/` có thêm `AnchorsIIoT-28march23.csv`).
Đường dẫn dữ liệu phải là tham số đầu tiên, các cờ đứng sau. Script không nhận `--raw`; `--raw` chỉ dùng với `python g3.py prepare`.

`run_all.sh` chạy lần lượt: prepare một lần (bỏ qua nếu `cache/` đã có) → chạy từng variant → vẽ đồ thị → so sánh. Fold đã xong sẽ được bỏ qua khi chạy lại.

Tùy chọn: `VARIANTS="g3 sia" ./run_all.sh ...`, `... --epochs 60 --tag short`, `... --folds 0,1`, `FORCE_PREPARE=1 ./run_all.sh ...`.

Từng lệnh riêng:

```bash
python g3.py prepare --raw <thư mục dữ liệu>
python g3.py run --variant sia --infer stream      # g3 | sia | sia_cnnae
python g3.py plot --variant sia                    # vẽ lại đồ thị từ JSON
python g3.py compare                               # so sánh các variant -> compare/
python g3.py inspect --variant g3 --set RACKS --packet 5918
```

## 4. Cấu trúc thư mục

```
g3.py                  entry point
run_all.sh             prepare -> run 3 variant -> plot -> compare
requirements.txt
g3_pkg/
  config.py            hằng số, ENC / PRIOR / Q / G3, VARIANTS, apply_variant
  paths.py             P.out / P.cache, log()
  cli.py               prepare | run | inspect | plot | compare
  data/                raw, tdoa, prepare, cache, splits, views
  models/              prior (3 variant), cir_encoder (CNN-AE), sia_lstm, link
  training/            prior_windowed (g3), prior_streaming (sia), train_prior, train_link, pipeline
  fusion/              solver (block 3), fuser (block 3 + 4)
  evaluation/          metrics, report, plots, compare
  commands/            run, inspect_packet
cache/                 sinh ra bởi prepare, dùng chung cho cả 3 variant (kể cả views.npz)
runs/  runs_sia/  runs_sia_cnnae/    sinh ra bởi run, mỗi variant một thư mục
compare/               sinh ra bởi compare
logs/                  log của run_all.sh
```

## 5. Kết quả lưu lại (mỗi variant)

```
runs*/results.json                  MAE validation (view S, D, O, J) và RACKS2
runs*/REPORT.md                     bảng kết quả
runs*/P1_f{k}.json                  lịch sử từng epoch của prior: train_loss, val_mse (+ train_recon, ae_pretrain_loss)
runs*/link_f{k}.json                lịch sử từng epoch của link net: train_nll, val_link_mae
runs*/history_prior.csv, history_link.csv
runs*/*.pt                          trọng số (prior, link) của từng fold
runs*/plots/prior_loss_all_folds.png    train loss + validation MSE, các fold chồng lên nhau
runs*/plots/prior_loss_per_fold.png     mỗi fold một ô
runs*/plots/ae_loss.png                 loss autoencoder (chỉ sia_cnnae)
runs*/plots/link_loss.png               loss link network
runs*/plots/validation_mae.png          MAE validation theo fold và view, prior-only so với toàn pipeline
runs*/plots/racks2_mae.png              MAE RACKS2 theo model và theo nhóm
compare/compare_loss.png, compare_mae.png, compare.csv, compare.md
```

## 6. Kết quả

### 6.1 Dữ liệu (từ bước prepare)

| | RACKS | RACKS2 |
|---|---|---|
| Số packet giữ lại (có ground truth trong 50 ms) | 13 076 | 6 888 |
| Số anchor trung bình mỗi packet | 6.21 | 4.92 |
| Master anchor | 0x9CD3 | 0x1578 |
| MAE của TDoA cổ điển (3D) | 1.416 m | 1.660 m |

Tập anchor chung: 15 anchor. RACKS có thêm 2 anchor phụ, RACKS2 có thêm 6.

### 6.2 Lần chạy `--smoke` (2 fold x 2 epoch), chỉ để kiểm tra pipeline

MAE 3D, đơn vị m. J là trung bình của ba góc nhìn S, D, O trên validation RACKS.

| variant | J | S | D | O | RACKS2 (trung bình các model ± std) | RACKS2 (gộp model) |
|---|---|---|---|---|---|---|
| g3 | 1.163 | 0.915 | 1.241 | 1.332 | 1.303 ± 0.024 | 1.299 |
| sia | 1.159 | 0.928 | 1.245 | 1.304 | 1.167 ± 0.030 | 1.165 |
| sia_cnnae | 1.238 | 1.020 | 1.309 | 1.384 | 1.237 ± 0.079 | 1.236 |

**Không dùng bảng này để so sánh các variant.** Mỗi mô hình mới train 2 epoch (loss còn đang giảm mạnh), chỉ chạy 2 fold, nên chênh lệch giữa ba dòng chỉ là nhiễu của lần train quá ngắn. Điều bảng này xác nhận được: cả ba variant chạy hết pipeline (prepare, train, validation, RACKS2, vẽ đồ thị, so sánh) và hội tụ theo đúng hướng (loss giảm giữa epoch 0 và 1). Ở variant `sia`, hai chế độ inference `stream` và `window` cho validation MSE gần như trùng nhau sau 2 epoch.

Thời gian tham khảo từ log smoke (GPU, rất sơ bộ): khoảng 2 giây mỗi epoch ở `sia` và `sia_cnnae`, dưới 1 giây mỗi epoch ở `g3`. Bước tạo views (210 698 lần giải TDoA) mất khoảng 47 giây và chỉ chạy một lần.

### 6.3 Kết quả đầy đủ (5 fold x 350 epoch)

Chạy ngày 15/11/2026, GPU, 1 lần chạy mỗi variant. MAE 3D, đơn vị m. "std" là độ lệch chuẩn giữa 5 model (mỗi model train trên một fold), không phải giữa các seed.

| variant | J validation | S | D | O | RACKS2 (TB ± std 5 model) | RACKS2 (gộp 5 model) | thời gian |
|---|---|---|---|---|---|---|---|
| g3 | 0.2445 | 0.1945 | 0.2399 | 0.2992 | 0.2939 ± 0.0075 | 0.2894 | 0.17 h |
| sia (stream) | **0.2430** | 0.1938 | 0.2389 | 0.2962 | **0.2769 ± 0.0135** | **0.2702** | 0.85 h |
| sia_cnnae (stream) | 0.2454 | 0.1959 | 0.2444 | 0.2961 | 0.2978 ± 0.0250 | 0.2897 | 0.93 h |

Tham chiếu từ nghiên cứu PA1 (11/11/2026) cho `g3`: RACKS2 0.289 ± 0.008 m, validation J 0.243 m. Bản `g3` trong package này cho 0.294 ± 0.008 và 0.2445, tức tái lập được trong phạm vi sai số.

Validation MSE tốt nhất của prior (đơn vị m², chọn theo epoch tốt nhất):

| variant | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|
| g3 | 0.0683 | 0.0144 | 0.0349 | 0.0430 | 0.0561 |
| sia | 0.0584 | 0.0158 | 0.0276 | 0.0715 | 0.0527 |
| sia_cnnae | 0.0673 | 0.0209 | 0.0386 | 0.0750 | 0.0589 |

Link network giống nhau ở cả ba variant: MAE link trên validation giảm từ 0.095–0.120 m xuống 0.078–0.098 m.

**Nhận xét**
- Trên validation RACKS, ba variant gần như bằng nhau (J chênh nhau 0.0024 m), nên chưa thể nói variant nào tốt hơn.
- Trên RACKS2, `sia` tốt nhất (0.277 so với 0.294 của `g3`, chênh 0.017 m). Mức chênh này chỉ cỡ 1–2 lần std giữa các model và mới có một lần chạy mỗi variant, nên đây là gợi ý, chưa phải kết luận. Muốn khẳng định cần thêm seed.
- `sia_cnnae` không cải thiện so với `sia` và có std lớn nhất trên RACKS2 (0.025).
- Chi phí: `sia` và `sia_cnnae` train lâu hơn `g3` khoảng 5 lần (vòng LSTM chạy tuần tự theo packet).
- Ở `sia`, validation MSE của chế độ `stream` dao động mạnh giữa các epoch (fold 0 và fold 3), và ở fold 3 `window` thấp hơn `stream` rõ rệt về cuối (0.053 so với 0.100 ở epoch cuối). Có thể thử `--infer window`.

### 6.4 Tham chiếu từ paper

Coppens, Shahid, De Poorter, "UWB TDoA Error Correction Using Transformers: Patching and Positional Encoding Strategies", IEEE Trans. Wireless Commun., vol. 25, 2026 (DOI 10.1109/TWC.2025.3628168). Paper dùng cùng môi trường IIoT lab (15 anchor) và sửa trực tiếp vị trí TDoA từ CIR, mỗi packet một lần, không dùng lịch sử.

**Dữ liệu của paper (Bảng II)**

| | số anchor | số vị trí | MAE TDoA chưa sửa |
|---|---|---|---|
| Training | 15 | 15 505 | 1.41 m |
| Evaluation | 15 | 7 123 | 1.48 m |

Dữ liệu của mình: RACKS 13 076 packet (TDoA 1.416 m), RACKS2 6 888 packet (TDoA 1.660 m).

**Kết quả trên tập evaluation (Bảng V và phần VI), đơn vị m, sai số 3D**

| cấu hình | MAE | CEP50 | CEP75 | CEP90 | CEP95 | CEP99 |
|---|---|---|---|---|---|---|
| TDoA chưa sửa | 1.48 | 0.59 | 1.72 | 4.43 | 5.37 | 9.22 |
| Cấu hình 1: multi-CIR, fixed, d_model 8, L_patch 75 | | 0.23 | 0.66 | 1.36 | 2.03 | 3.68 |
| Cấu hình 7: multi-CIR, fixed, d_model 16, L_patch 6 | | 0.22 | 0.53 | 1.04 | 1.47 | 2.73 |
| Cấu hình 8: per-CIR, time-based, d_model 64, L_patch 150, spatial | | 0.20 | 0.51 | 1.01 | 1.42 | 2.60 |
| **Cấu hình 9: per-CIR, fixed, d_model 64, L_patch 150, spatial** | **0.39** | 0.19 | 0.52 | 1.07 | 1.34 | 2.35 |

Bảng V chỉ cho CEP; MAE được nêu trong chữ: cấu hình tốt nhất 0.39 m (giảm 73.6% so với TDoA), multi-CIR fixed tốt nhất 0.42 m, multi-CIR time-based tốt nhất 0.53 m, per-CIR time-based spatial có MAE thấp nhất 0.41 m. Paper quét 252 cấu hình; paper không nói rõ cấu hình tốt nhất được chọn trên tập nào.

Thiết lập huấn luyện của paper: encoder 4 layer (mục VI; mục IV.E lại viết 6), 8 head, FFN 256, dropout 0.15, Adam, batch 64, MSE, warm-up 5% rồi giảm tuyến tính từ 0.001, tối đa 350 epoch, early stopping theo validation loss. Cấu hình 9 chạy 12.72 ms mỗi lần suy luận, 1.1 MB, trên GTX 1080 Ti.

**So sánh với các phương pháp khác trên tập con (Bảng VII)**: tập con bỏ vùng x khoảng −21 đến −15 m như trong [9], nên TDoA chỉ còn MAE 0.45 m.

| phương pháp | MAE | CEP75 | CEP90 | CEP95 |
|---|---|---|---|---|
| TDoA truyền thống | 0.45 | 0.46 | 1.04 | 1.47 |
| Sửa DDoA bằng CNN [12] | 0.47 | 0.56 | | 1.22 |
| DEC + k-means [9] | 0.33 | 0.34 | 0.55 | 0.74 |
| Paper, per-CIR fixed | 0.19 | 0.20 | 0.33 | 0.55 |

**Zone chưa thấy khi train (Hình 13, sai số trung vị)**: Zone 1 (thoáng) 0.196 → 0.145 m; Zone 2 (đầu dãy kệ) 0.567 → 0.290 m; Zone 3 (cuối dãy kệ, NLOS nặng) 2.301 → 1.317 m (TDoA → sau khi sửa).

**Đặt cạnh kết quả của package này (RACKS2, MAE 3D)**

| | MAE | giảm so với TDoA |
|---|---|---|
| TDoA trên RACKS2 của mình | 1.660 | |
| g3 | 0.294 | 82.3% |
| sia | 0.277 | 83.3% |
| sia_cnnae | 0.298 | 82.1% |
| Paper, cấu hình 9 (TDoA 1.48) | 0.39 | 73.6% |

Đây không phải so sánh cùng điều kiện, chỉ nên coi là mốc tham khảo:
- Package này dùng thêm ngữ cảnh thời gian (prior nhìn 16 packet hoặc cả luồng, solver cửa sổ 32 packet) và tự hiệu chuẩn offset; paper sửa từng packet riêng lẻ.
- Cách chọn packet khác: TDoA gốc trên tập test là 1.660 m ở đây so với 1.48 m ở paper (6 888 so với 7 123 vị trí). Nguyên nhân chưa được kiểm tra.
- Cách tách dữ liệu khác: paper train trên các quỹ đạo training và đánh giá trên một quỹ đạo riêng (cùng tập evaluation); package này train 5 model theo 5 fold thời gian của RACKS rồi test trên RACKS2. Phần zone chưa thấy của paper chưa được chạy ở đây.

## 7. Khác so với 3 file gốc

- Cache dùng chung `cache/`; các view augmentation lưu ở `cache/views.npz`, tính một lần cho cả ba variant.
- `--smoke` ghi ra thư mục `*_smoke` để không bị coi là "fold đã xong" khi chạy thật.
- Thêm `--epochs`, `--folds`, `--tag`.
- Link network ghi thêm loss và validation MAE mỗi epoch (chỉ để vẽ đồ thị, không đổi huấn luyện).
- Thứ tự khởi tạo module và thứ tự lấy số ngẫu nhiên giữ nguyên như file gốc.
