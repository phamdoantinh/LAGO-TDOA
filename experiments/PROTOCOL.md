# Quy tắc và danh mục thực nghiệm LAGO-TDoA

## Quy tắc chung

1. **Chỉ chọn siêu tham số trên validation RACKS.** Dùng 5 fold thời gian liên tục, bỏ 5 s quanh fold validation. `J` là trung bình MAE 3-D của 3 góc nhìn `S`, `D`, `O`. `RACKS2` chỉ dùng để báo cáo, không dùng để chọn cấu hình.
2. **Cấu hình bộ giải mặc định:** `K = 32`, `kappa = 0.1`, `vel_prior = 0.2` s², `huber = 0.25`, `gn_iters = 20`, `lm = 1e-3`, `cal_chunk = 32`.
3. **Kiểm tra đầu vào trước khi chạy (`sanity_and_audit.py`):** phải tái lập `J` và dự đoán `RACKS2` của `runs/` chính thức với sai số < `1e-5` m (`J`) và < `1e-3` m (`RACKS2`).
4. **Tiêu chuẩn chênh lệch nhất quán theo fold:** `|TB(a - b)| > SD(a - b)`, cùng chiều trên ít nhất 4/5 fold, và `|TB| > ngưỡng seed` (xác định từ `seed_stability.py`).

## Danh sách module thí nghiệm (`experiments/`)

| Module | Nội dung (tương ứng cũ) | Phụ thuộc |
|---|---|---|
| `sanity_and_audit.py` | Kiểm tra split, sha256, đối chiếu `runs/` (E10) | `cache/`, `runs/` |
| `link_uncertainty.py` | Độ tin cậy `sigma_hat` của LinkNet, quantile bins, NLL (E3) | `runs/` |
| `fusion_ablation.py` | Ablation bias, trọng số `sigma_hat`, chuẩn hóa, calibration (E4) | `runs/` |
| `prior_weak_direction.py` | Schur complement, điều kiện hóa, thử dịch `mu`, `kappa=0` (E6) | `runs/` |
| `online_calibration.py` | Tracking offset (static/step/drift) & so với hằng số tĩnh (E8, E12) | `runs/` |
| `augmentation_ablation.py` | NoAug (1) vs Dropout P0 (9) vs P1 (17) (E1) | `cache/`, `runs/` |
| `single_packet_bench.py` | Prior-1pkt, LAGO-1pkt (K=1), LAGO-1pkt + KF (Test Bench, E13) | `cache/`, `runs/` |
| `component_ladder.py` | Bậc P0 → P1 → L1 → L2 → LAGO → LAGO+Aux (g3_ladder) | `augmentation_ablation` |
| `temporal_evidence.py` | Phá lịch sử lúc infer & train lại cửa sổ 1, 4, 8, 16 (E7a, E7b) | `single_packet_bench` |
| `chunk_sensitivity.py` | Độ nhạy `(chunk x chunks_per_step)` (E2) | `cache/`, `runs/` |
| `seed_stability.py` | Dao động theo seed `100+f`, `200+f` (E11) | `cache/`, `runs/` |
| `baseline_comparison.py` | So với `baselines/coppens2026` (+KF, +Aug9/17, +Blocks 3–4, bootstrap) (E5, E14–E16) | `baselines/coppens2026`, `single_packet_bench` |
| `spatial_breakdown.py` | Tách lỗi XY / Z và theo vùng West / Middle / East (E9) | `baseline_comparison`, `single_packet_bench`, `component_ladder` |
