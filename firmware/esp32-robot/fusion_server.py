import csv
from datetime import datetime
import socket
import struct

HOST = "0.0.0.0"
PORT = 8000
PACKET_SIZE = 30  # Cấu trúc 30 bytes: <2B I I 5s i i f B B B
CSV_FILENAME = "fusion_log.csv"

# Hệ số quy đổi xung FC-33 ra cm (Ví dụ: bánh xe D=6.5cm, đĩa 20 lỗ -> 1 xung = 1.021 cm)
CM_PER_TICK = 1.021


def verify_crc(pkt: bytes) -> bool:
  calc_crc = 0
  for b in pkt[:-1]:
    calc_crc ^= b
  return calc_crc == pkt[-1]


def main():
  csv_file = open(CSV_FILENAME, mode="a", newline="", encoding="utf-8")
  csv_writer = csv.writer(csv_file)
  if csv_file.tell() == 0:
    csv_writer.writerow([
        "pc_time",
        "esp_ts_ms",
        "uwb_seq",
        "uwb_hex_ts",
        "turn_120_bin",
        "segment_id",
        "left_ticks",
        "right_ticks",
        "left_cm",
        "right_cm",
        "avg_distance_cm",
        "imu_angle_deg",
    ])
    csv_file.flush()

  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(1)
    print(f"[*] Dang lang nghe Dual-Encoder Fusion tren {HOST}:{PORT}...")
    print(f"[*] Du lieu duoc luu tu dong vao file: {CSV_FILENAME}")

    try:
      while True:
        conn, addr = server.accept()
        print(f"[+] ESP32 da ket noi tu {addr}")
        buf = bytearray()

        try:
          while True:
            chunk = conn.recv(1024)
            if not chunk:
              print("[-] ESP32 ngat ket noi.")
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

              pkt = bytes(buf[:PACKET_SIZE])
              if not verify_crc(pkt):
                del buf[0]
                continue

              del buf[:PACKET_SIZE]

              # Giải nén 30 bytes Little-Endian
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
                  _,
              ) = struct.unpack("<2BII5siifBBB", pkt)

              hex_ts = uwb_ts5.hex().upper()
              left_cm = left_ticks * CM_PER_TICK
              right_cm = right_ticks * CM_PER_TICK
              avg_cm = 0.5 * (left_cm + right_cm)
              pc_now = datetime.now().strftime("%H:%M:%S.%f")[:-3]

              # In ra màn hình console
              print(
                  f"[{esp_ts_ms:8d} ms] TX,{uwb_seq},{hex_ts} | "
                  f"Bin120: {turn_120_bin} (Seg #{segment_id:02d}) | "
                  f"Ticks(L/R): {left_ticks:4d}/{right_ticks:4d} "
                  f"(Avg: {avg_cm:6.2f} cm) | "
                  f"Ang: {imu_angle:5.1f}°",
                  flush=True,
              )

              # Lưu vào CSV
              csv_writer.writerow([
                  pc_now,
                  esp_ts_ms,
                  uwb_seq,
                  hex_ts,
                  turn_120_bin,
                  segment_id,
                  left_ticks,
                  right_ticks,
                  f"{left_cm:.2f}",
                  f"{right_cm:.2f}",
                  f"{avg_cm:.2f}",
                  f"{imu_angle:.2f}",
              ])
              csv_file.flush()

        except ConnectionResetError:
          print("[-] Ket noi TCP bi reset.")
        finally:
          conn.close()
    except KeyboardInterrupt:
      print("\n[!] Da dung Server.")
    finally:
      csv_file.close()


if __name__ == "__main__":
  main()
