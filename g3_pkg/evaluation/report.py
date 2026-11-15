"""REPORT.md of one run."""
import time

import numpy as np

from ..config import G3, V, VIEWS
from ..paths import P


def report(res, folds):
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    v, r = res["validation"], res["racks2"]
    name = V["name"]
    L = [f"# {name}: kết quả", "", f"Sinh tự động bởi `python g3.py run --variant {name}` lúc {time.strftime('%Y-%m-%d %H:%M')}. "
         f"Cấu hình: K = {G3['K']}, κ = {G3['kappa']}, prior P1, block 1 = {V['prior_kind']} + {V['cir_encoder']}.", "",
         "## Validation RACKS (5 fold thời gian liên tục, MAE 3D, m)", "",
         "| | " + " | ".join(f"fold {f}" for f in folds) + " | trung bình |", "|---|" + "---|" * (len(folds) + 1)]
    for k in VIEWS:
        L.append(f"| G3, góc nhìn {k} | " + " | ".join(f3(x) for x in v["G3_mae"][k]) + f" | {f3(np.mean(v['G3_mae'][k]))} |")
    L.append("| **G3, J = TB(S, D, O)** | " + " | ".join(f3(x) for x in v["J"]) + f" | **{f3(np.mean(v['J']))}** |")
    for k in VIEWS:
        L.append(f"| chỉ mạng prior P1, {k} | " + " | ".join(f3(x) for x in v["prior_P1_mae"][k]) + f" | {f3(np.mean(v['prior_P1_mae'][k]))} |")
    L += ["", f"Bộ tự hiệu chuẩn dò lại offset bơm vào ở góc nhìn O (tương quan theo fold): {', '.join(f'{x:.2f}' for x in v['calibration_check_corr'])}.",
          f"Khoảng cách nhỏ nhất giữa gói train và gói validation: {v['min_gap_s']:.1f} s.", "",
          "## RACKS2 (MAE 3D, m)", "",
          f"- TDoA cổ điển: {f3(r['tdoa_mae'])}",
          f"- Chỉ mạng prior P1 ({len(r['G3_per_model'])} model): {f3(np.mean(r['prior_P1_mae_per_model']))}",
          f"- **G3 ({len(r['G3_per_model'])} model): {f3(r['G3_mae_mean'])} ± {f3(r['G3_mae_std'] or 0)}**; từng model: {', '.join(f3(m['mae']) for m in r['G3_per_model'])}",
          f"- G3 gộp các model: MAE {f3(r['G3_ensemble']['mae'])}, CEP50 {f3(r['G3_ensemble']['cep50'])}, CEP90 {f3(r['G3_ensemble']['cep90'])}", "",
          "| Nhóm | Số gói | MAE G3 (TB các model) |", "|---|---|---|"]
    for q, val in r["G3_groups_mean"].items():
        L.append(f"| {q} | {r['group_sizes'][q]} | {f3(val)} |")
    L += ["", "Tham chiếu (nghiên cứu PA1, 11/11/2026): G3 RACKS2 0,289 ± 0,008; validation J 0,243.", "",
          "Đồ thị loss / validation: thư mục `plots/` cạnh file này."]
    (P.out / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
