# G3 family (g3 / sia / sia_cnnae)

Ba biến thể của block 1 (prior network) dùng chung một pipeline. Block 2-4 (link network, window solver,
online calibration), dữ liệu, fold, validation view đều giống nhau.

| variant | mã hóa CIR | encoder layers | temporal | train prior | inference | thư mục ra |
|---|---|---|---|---|---|---|
| `g3` | Linear 150→64 | 4 | transformer, cửa sổ 16 | chunk 24 | window 16 | `runs/` |
| `sia` | Linear 150→64 | 4 | SIA-LSTM | chunk 24 + burn-in (truncated BPTT) | `--infer stream` / `window` | `runs_sia/` |
| `sia_cnnae` | CNN autoencoder (pretrain + recon loss) | 1 | SIA-LSTM | như `sia` | như `sia` | `runs_sia_cnnae/` |

## Chạy tất cả một lệnh

```bash
pip install -r requirements.txt
./run_all.sh /path/to/dataset_root --smoke     # kiểm tra pipeline trước (2 fold x 2 epoch, ra thư mục *_smoke)
./run_all.sh /path/to/dataset_root             # chạy thật: prepare 1 lần, 3 variant, vẽ đồ thị, so sánh
```

`dataset_root` chứa `RACKS/` và `RACKS2/` (mỗi thư mục có `processed_full.csv`, `gt.csv`; `RACKS/` có thêm `AnchorsIIoT-28march23.csv`).
Fold nào đã xong sẽ được bỏ qua khi chạy lại, nên chạy dở có thể chạy tiếp.

Tùy chọn: `VARIANTS="g3 sia" ./run_all.sh ...`, `... --epochs 60 --tag short`, `... --folds 0,1`.

## Từng lệnh

```bash
python g3.py prepare --raw <root>                       # raw -> cache/ (dùng chung cho cả 3 variant)
python g3.py run --variant sia --infer stream           # g3 | sia | sia_cnnae
python g3.py plot --variant sia                         # vẽ lại đồ thị từ file JSON của lần chạy
python g3.py compare                                    # bảng + đồ thị so sánh các variant -> compare/
python g3.py inspect --variant g3 --set RACKS --packet 5918
```

## Kết quả lưu lại (mỗi variant)

```
runs*/results.json            MAE validation (view S, D, O, J) và RACKS2
runs*/REPORT.md               bảng kết quả
runs*/P1_f{k}.json            lịch sử từng epoch của prior: train_loss, val_mse (+ train_recon, ae_pretrain_loss)
runs*/link_f{k}.json          lịch sử từng epoch của link net: train_nll, val_link_mae
runs*/history_prior.csv, history_link.csv
runs*/plots/prior_loss_all_folds.png    train loss + validation MSE, 5 fold chồng lên nhau
runs*/plots/prior_loss_per_fold.png     mỗi fold một ô (SIA: thêm chế độ inference còn lại)
runs*/plots/ae_loss.png                 (sia_cnnae) loss autoencoder
runs*/plots/link_loss.png               loss link network
runs*/plots/validation_mae.png          MAE validation theo fold và view, prior-only so với toàn pipeline
runs*/plots/racks2_mae.png              MAE RACKS2 theo model và theo nhóm
runs*/*.pt                    trọng số (prior, link) của từng fold
compare/compare_loss.png, compare_mae.png, compare.csv, compare.md
```

## Cấu trúc code

```
g3.py                  entry point
run_all.sh             prepare -> run 3 variant -> plot -> compare
g3_pkg/
  config.py            hằng số, ENC/PRIOR/Q/G3, VARIANTS, apply_variant
  paths.py             P.out / P.cache, log()
  cli.py
  data/                raw, tdoa, prepare, cache, splits, views
  models/              prior (3 variant), cir_encoder (CNN-AE), sia_lstm, link
  training/            prior_windowed (g3), prior_streaming (sia), train_prior, train_link, pipeline
  fusion/              solver (gn, block 3), fuser (block 3+4)
  evaluation/          metrics, report, plots, compare
  commands/            run, inspect_packet
```

## Khác so với 3 file gốc

- Cache dùng chung `cache/`; các view augmentation lưu ở `cache/views.npz` (trước đây nằm trong từng thư mục `runs*`), tính 1 lần cho cả 3 variant.
- `--smoke` ghi ra thư mục `*_smoke` để không bị coi là "fold đã xong" khi chạy thật.
- Thêm `--epochs`, `--folds`, `--tag`.
- Link network ghi thêm loss và validation MAE mỗi epoch (chỉ để vẽ đồ thị, không đổi huấn luyện).
- Thứ tự khởi tạo module và thứ tự lấy số ngẫu nhiên giữ nguyên như file gốc.
