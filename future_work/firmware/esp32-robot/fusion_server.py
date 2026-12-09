import csv
from datetime import datetime
import math
import os
import socket
import struct

HOST = "0.0.0.0"
PORT = 8000
CSV_FILENAME = "fusion_log.csv"

# Gói tin 34 bytes Little-Endian, phải khớp sync_packet_t trong main/esp32-robot.c:
#   sync[2] | esp_ts_ms u32 | uwb_seq u32 | uwb_ts 5B | left i32 | right i32 |
#   angle3d f32 | turn_120 u8 | segment u8 | yaw_deg f32 | crc u8
PACKET_FORMAT = "<2BII5siifBBfB"
PACKET_SIZE = struct.calcsize(PACKET_FORMAT)  # = 34

# 12 cột đầu giữ nguyên thứ tự như bản cũ, 4 cột mới thêm vào cuối
CSV_HEADER = [
    "pc_time",
    "esp_ts_ms",
    "uwb_seq",
    "uwb_hex_ts",
    "turn_120_bin",
    "segment_id",
    "left_ticks",       # Số xung ĐÃ LỌC (reset về 0 mỗi lần rẽ 120 độ)
    "right_ticks",
    "left_cm",
    "right_cm",
    "avg_distance_cm",
    "imu_angle_deg",    # Góc 3D firmware dùng để bắt sự kiện rẽ 120 độ
    "yaw_deg",          # Góc yaw có dấu, liên tục (CCW dương)
    "left_raw",         # Số xung THÔ từ ESP32 (để đối chiếu / xử lý lại nếu cần)
    "right_raw",
    "filter_note",      # VD "R-12" = gói này bị bỏ 12 xung ma của bánh phải
]

# Hệ số quy đổi xung FC-33 ra cm (Ví dụ: bánh xe D=6.5cm, đĩa 20 lỗ -> 1 xung = 1.021 cm)
CM_PER_TICK = 1.021

# ================= BỘ LỌC XUNG MA ENCODER =================
# FC-33 chỉ có 1 kênh: KHÔNG biết chiều quay, và bánh lỗi chỉ đếm THỪA (xung ma).
# Bộ lọc gom các gói đang chuyển động thành từng "đợt" (tới khi robot đứng yên,
# hoặc tối đa MAX_EPISODE_PACKETS gói), rồi đối chiếu số xung với góc yaw IMU:
#   1. Chỉ 1 bánh quay -> robot bắt buộc phải xoay. IMU không thấy xoay => xung ma, bỏ hết.
#   2. 2 bánh cùng quay: độ chênh |R - L| không được vượt quá mức mà góc xoay IMU
#      cho phép. Vượt => bánh nhiều xung hơn bị đếm thừa, cắt phần vượt.
#   (Xoay tại chỗ: 2 bánh ngược chiều nhưng encoder không biết chiều -> giữ nguyên.)
ENABLE_GHOST_FILTER = True  # Đặt False khi test robot kê bánh lên (bánh quay mà robot không xoay)
WHEEL_BASE_CM = 15.0        # Khoảng cách giữa tâm 2 bánh (cm) - HÃY ĐO LẠI trên robot thật
WHEEL_BASE_TOL = 1.0        # Khoảng cách bánh "hiệu dụng" (có trượt bánh) có thể nằm trong
                            # [WHEEL_BASE_CM/(1+TOL), WHEEL_BASE_CM*(1+TOL)]. Chưa hiệu chỉnh
                            # -> 1.0 (nửa..gấp đôi, cắt rất thận trọng). Đã hiệu chỉnh -> 0.3.
MAX_EPISODE_PACKETS = 4     # Độ dài tối đa 1 đợt (~1 s) => dòng log trễ tối đa ~1 s
MIN_ROT_DEG = 1.0           # Góc tối thiểu để coi là IMU "thấy robot xoay"
ROT_MATCH_RATIO = 0.5       # Chỉ 1 bánh quay: IMU phải thấy >= 50% góc xoay kỳ vọng
TOL_TICKS = 2.0             # Sai số cho phép: lượng tử hóa encoder (xung)
TOL_DIST_RATIO = 0.05       # + 5% quãng đường (2 bánh lệch đường kính chút ít)


def verify_crc(pkt: bytes) -> bool:
  calc_crc = 0
  for b in pkt[:-1]:
    calc_crc ^= b
  return calc_crc == pkt[-1]


def allocate_keep(d_trim, d_other, cut):
  """Phân bổ `cut` xung cần bỏ của 1 bánh cho từng gói trong đợt.

  Ưu tiên bỏ ở các gói mà bánh này nhảy nhiều hơn bánh kia (dấu hiệu xung ma rõ
  nhất), phần còn lại chia theo tỷ lệ. Trả về số xung GIỮ LẠI (số nguyên) mỗi gói.
  """
  total = sum(d_trim)
  cut = max(0.0, min(float(total), cut))
  excess = [max(0, a - b) for a, b in zip(d_trim, d_other)]
  excess_sum = sum(excess)
  cut_excess = min(cut, excess_sum)
  keep = [a - (cut_excess * e / excess_sum if excess_sum else 0.0)
          for a, e in zip(d_trim, excess)]
  keep_sum = sum(keep)
  cut_rest = cut - cut_excess
  if keep_sum > 0 and cut_rest > 0:
    keep = [k - cut_rest * k / keep_sum for k in keep]

  # Làm tròn tích lũy để tổng số nguyên khớp, mỗi gói nằm trong [0, d]
  kept, cum, prev = [], 0.0, 0
  for k, d in zip(keep, d_trim):
    cum += k
    now = int(math.floor(cum + 0.5))
    kept.append(max(0, min(d, now - prev)))
    prev = now
  return kept


class EncoderGhostFilter:
  """Lọc xung ma của encoder bằng bộ đệm tạm theo đợt + đối chiếu yaw IMU."""

  def __init__(self, raw_left, raw_right, yaw):
    self.prev_left = raw_left
    self.prev_right = raw_right
    self.prev_yaw = yaw
    self.left = 0              # Số xung đã lọc (giá trị ghi vào log)
    self.right = 0
    self.episode = []          # Bộ đệm tạm: [(pkt, dL, dR), ...]
    self.episode_yaw0 = yaw    # Yaw ngay trước gói đầu tiên của đợt

  def _cuts(self, total_l, total_r, rot_deg):
    """Số xung ma cần bỏ (cut_L, cut_R) của cả đợt."""
    if not ENABLE_GHOST_FILTER:
      return 0.0, 0.0
    # Dùng khoảng cách bánh LỚN nhất có thể -> góc xoay giải thích được nhiều
    # chênh lệch nhất -> chỉ cắt phần chắc chắn là xung ma.
    wheel_base_max = WHEEL_BASE_CM * (1.0 + WHEEL_BASE_TOL)

    # 1. Chỉ 1 bánh quay
    if total_l == 0 or total_r == 0:
      moved = total_l + total_r
      expected_deg = math.degrees(moved * CM_PER_TICK / wheel_base_max)
      if rot_deg >= max(MIN_ROT_DEG, ROT_MATCH_RATIO * expected_deg):
        return 0.0, 0.0                      # Cua / xoay quanh 1 bánh thật
      return float(total_l), float(total_r)  # IMU không thấy xoay -> xung ma

    # 2. Cả 2 bánh quay: chênh lệch tối đa mà góc xoay IMU cho phép (quy ra xung)
    allowed_diff = math.radians(rot_deg) * wheel_base_max / CM_PER_TICK
    diff = total_r - total_l
    ghost = abs(diff) - allowed_diff
    if ghost > TOL_TICKS + TOL_DIST_RATIO * 0.5 * (total_l + total_r):
      return (0.0, ghost) if diff > 0 else (ghost, 0.0)
    return 0.0, 0.0

  def _commit(self, pkt, kept_l, kept_r, note):
    self.left += kept_l
    self.right += kept_r
    return (pkt, self.left, self.right, note)

  def _finish(self, yaw_end=None):
    """Chốt đợt đang đệm: tính phần xung ma, trả về các dòng sẵn sàng ghi."""
    if not self.episode:
      return []
    episode, self.episode = self.episode, []
    if yaw_end is None:
      yaw_end = episode[-1][0]["yaw"]
    d_lefts = [dl for _, dl, _ in episode]
    d_rights = [dr for _, _, dr in episode]
    rot_deg = abs(yaw_end - self.episode_yaw0)
    cut_l, cut_r = self._cuts(sum(d_lefts), sum(d_rights), rot_deg)
    kept_l = allocate_keep(d_lefts, d_rights, cut_l)
    kept_r = allocate_keep(d_rights, d_lefts, cut_r)

    out = []
    for (pkt, dl, dr), kl, kr in zip(episode, kept_l, kept_r):
      notes = []
      if kl < dl:
        notes.append(f"L-{dl - kl}")
      if kr < dr:
        notes.append(f"R-{dr - kr}")
      out.append(self._commit(pkt, kl, kr, " ".join(notes)))
    return out

  def feed(self, pkt):
    """Nhận 1 gói, trả về danh sách (pkt, left, right, note) đã sẵn sàng ghi."""
    out = []
    raw_l, raw_r = pkt["left_raw"], pkt["right_raw"]

    # ESP32 tự reset encoder về 0 (lúc vượt 115 độ và lúc xoay xong)
    if pkt["turn"] == 1 or raw_l < self.prev_left or raw_r < self.prev_right:
      out += self._finish()
      self.prev_left = 0
      self.prev_right = 0
      self.left = 0
      self.right = 0

    d_left = raw_l - self.prev_left
    d_right = raw_r - self.prev_right
    yaw_before = self.prev_yaw
    self.prev_left, self.prev_right = raw_l, raw_r
    self.prev_yaw = pkt["yaw"]

    if d_left == 0 and d_right == 0:
      # Robot đứng yên -> chốt đợt trước đó. Tính cả góc xoay trong gói này vì
      # robot có thể còn xoay thêm chút ngay khi bánh vừa dừng.
      out += self._finish(yaw_end=pkt["yaw"])
      out.append(self._commit(pkt, 0, 0, ""))
      return out

    if not self.episode:
      self.episode_yaw0 = yaw_before
    self.episode.append((pkt, d_left, d_right))
    if len(self.episode) >= MAX_EPISODE_PACKETS:
      out += self._finish()
    return out

  def flush(self):
    """Chốt nốt đợt còn trong bộ đệm (khi dừng server)."""
    return self._finish()


def open_csv(path):
  """Mở file log để ghi tiếp. Nếu file cũ có cột khác thì đổi tên để giữ lại."""
  if os.path.exists(path) and os.path.getsize(path) > 0:
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
      old_header = next(csv.reader(f), [])
    if old_header != CSV_HEADER:
      root, ext = os.path.splitext(path)
      backup = f"{root}_old_{datetime.now():%Y%m%d_%H%M%S}{ext}"
      os.rename(path, backup)
      print(f"[!] {path} co dinh dang cot cu -> da doi ten thanh {backup}", flush=True)

  csv_file = open(path, mode="a", newline="", encoding="utf-8")
  csv_writer = csv.writer(csv_file)
  if csv_file.tell() == 0:
    csv_writer.writerow(CSV_HEADER)
    csv_file.flush()
  return csv_file, csv_writer


def main():
  csv_file, csv_writer = open_csv(CSV_FILENAME)

  def emit(pkt, left_ticks, right_ticks, note):
    """Ghi 1 dòng vào CSV, sau đó mới in ra terminal."""
    left_cm = left_ticks * CM_PER_TICK
    right_cm = right_ticks * CM_PER_TICK
    avg_cm = 0.5 * (left_cm + right_cm)

    csv_writer.writerow([
        pkt["pc_time"],
        pkt["esp_ts_ms"],
        pkt["uwb_seq"],
        pkt["hex_ts"],
        pkt["turn"],
        pkt["segment_id"],
        left_ticks,
        right_ticks,
        f"{left_cm:.2f}",
        f"{right_cm:.2f}",
        f"{avg_cm:.2f}",
        f"{pkt['angle']:.2f}",
        f"{pkt['yaw']:.2f}",
        pkt["left_raw"],
        pkt["right_raw"],
        note,
    ])
    csv_file.flush()

    tag = ""
    if note:
      tag = f" | loc {note} (raw L/R = {pkt['left_raw']}/{pkt['right_raw']})"
    print(
        f"[{pkt['esp_ts_ms']:8d} ms] TX,{pkt['uwb_seq']},{pkt['hex_ts']} | "
        f"Bin120: {pkt['turn']} (Seg #{pkt['segment_id']:02d}) | "
        f"Ticks(L/R): {left_ticks:4d}/{right_ticks:4d} "
        f"(Avg: {avg_cm:6.2f} cm) | "
        f"Ang: {pkt['angle']:5.1f}° | Yaw: {pkt['yaw']:7.1f}°{tag}",
        flush=True,
    )

  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(1)
    print(f"[*] Dang lang nghe Dual-Encoder Fusion tren {HOST}:{PORT}...")
    print(f"[*] Du lieu duoc luu tu dong vao file: {CSV_FILENAME}")

    # Trạng thái khởi động (chỉ áp dụng cho lần chạy đầu tiên của server)
    started = False
    base_left = None   # Giá trị thô của encoder ở gói đầu tiên nhận được
    base_right = None
    ghost_filter = None

    try:
      while True:
        conn, addr = server.accept()
        print(f"[+] ESP32 da ket noi tu {addr}", flush=True)
        buf = bytearray()
        valid_pkts = 0
        crc_fails = 0
        warned = False

        try:
          while True:
            chunk = conn.recv(1024)
            if not chunk:
              print("[-] ESP32 ngat ket noi.", flush=True)
              break
            buf.extend(chunk)

            # Sliding-window parser tìm header 0x55 0xAA
            while len(buf) >= PACKET_SIZE:
              if buf[0] != 0x55 or buf[1] != 0xAA:
                sync_pos = buf.find(b"\x55\xaa", 1)
                if sync_pos == -1:
                  buf = buf[-1:] if buf[-1] == 0x55 else bytearray()
                  break
                else:
                  del buf[:sync_pos]
                  if len(buf) < PACKET_SIZE:
                    break

              pkt_bytes = bytes(buf[:PACKET_SIZE])
              if not verify_crc(pkt_bytes):
                del buf[0]
                crc_fails += 1
                if valid_pkts == 0 and crc_fails >= 20 and not warned:
                  warned = True
                  print(
                      "[!] Nhan duoc du lieu nhung khong giai ma duoc goi tin nao. "
                      f"Kiem tra ESP32 da nap firmware moi (goi {PACKET_SIZE} bytes) chua.",
                      flush=True,
                  )
                continue

              del buf[:PACKET_SIZE]
              valid_pkts += 1

              # Giải nén 34 bytes Little-Endian
              (
                  _,
                  _,
                  esp_ts_ms,
                  uwb_seq,
                  uwb_ts5,
                  left_ticks,
                  right_ticks,
                  imu_angle,
                  turn_120_bin,
                  segment_id,
                  yaw_deg,
                  _,
              ) = struct.unpack(PACKET_FORMAT, pkt_bytes)

              # Quy tắc khởi động: so với lúc server mới chạy, chừng nào L hoặc R
              # vẫn chưa tăng (vẫn = 0 tương đối) thì chưa thu, chưa log.
              # ESP32 có thể đã chạy từ trước nên giá trị thô có thể sẵn != 0,
              # vì vậy phải so với mốc ban đầu chứ không so với 0 tuyệt đối.
              if not started:
                if (base_left is None or left_ticks < base_left
                    or right_ticks < base_right):
                  # Gói đầu tiên, hoặc ESP32 vừa tự reset encoder -> lấy lại mốc
                  base_left = left_ticks
                  base_right = right_ticks
                  continue
                if left_ticks == base_left or right_ticks == base_right:
                  continue
                # Cả hai bánh đều đã rời mốc -> reset cả hai về 0, bật bộ lọc
                started = True
                ghost_filter = EncoderGhostFilter(left_ticks, right_ticks, yaw_deg)
                print(
                    f"[*] Bat dau thu & log vao {CSV_FILENAME}: reset encoder ve 0 "
                    f"(offset L/R = {left_ticks}/{right_ticks})",
                    flush=True,
                )

              pkt = {
                  "pc_time": datetime.now().strftime("%H:%M:%S.%f")[:-3],
                  "esp_ts_ms": esp_ts_ms,
                  "uwb_seq": uwb_seq,
                  "hex_ts": uwb_ts5.hex().upper(),
                  "turn": turn_120_bin,
                  "segment_id": segment_id,
                  "left_raw": left_ticks,
                  "right_raw": right_ticks,
                  "angle": imu_angle,
                  "yaw": yaw_deg,
              }
              for row in ghost_filter.feed(pkt):
                emit(*row)

        except ConnectionResetError:
          print("[-] Ket noi TCP bi reset.", flush=True)
        finally:
          conn.close()
          # Mất kết nối -> chốt luôn đợt đang đệm để dữ liệu vào file ngay
          if ghost_filter is not None:
            for row in ghost_filter.flush():
              emit(*row)
    except KeyboardInterrupt:
      print("\n[!] Da dung Server.")
    finally:
      # Chốt nốt đợt còn trong bộ đệm tạm
      if ghost_filter is not None:
        for row in ghost_filter.flush():
          emit(*row)
      csv_file.close()


if __name__ == "__main__":
  main()
