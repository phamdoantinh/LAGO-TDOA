import socket
import struct

HOST = "0.0.0.0"
PORT = 8000
PACKET_SIZE = 31  # 2(sync) + 4(seq) + 4(ts) + 6(accel) + 6(gyro) + 2(temp) + 6(mag) + 1(crc)

# Hệ số chuyển đổi theo cấu hình trong code ESP32 (+-4g, +-500 dps, AK8963 16-bit)
ACCEL_SCALE = 8192.0  # LSB/g (cho dải +-4g)
GYRO_SCALE = 65.5  # LSB/(deg/s) (cho dải +-500 dps)
MAG_SCALE = 0.15  # uT/LSB (cho AK8963 16-bit)


def verify_crc(pkt: bytes) -> bool:
  calc_crc = 0
  for b in pkt[:-1]:
    calc_crc ^= b
  return calc_crc == pkt[-1]


def main():
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(1)
    print(f"[*] Dang lang nghe MPU9250 TCP tren {HOST}:{PORT}...")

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

          # Sliding window parser tìm 0x55 0xAA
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
            if verify_crc(pkt):
              del buf[:PACKET_SIZE]
              # Giải nén Little-Endian: <2B I I 3h 3h h 3h B
              unpacked = struct.unpack("<2BII3h3hh3hB", pkt)
              seq = unpacked[2]
              ts_ms = unpacked[3]
              ax, ay, az = [v / ACCEL_SCALE for v in unpacked[4:7]]
              gx, gy, gz = [v / GYRO_SCALE for v in unpacked[7:10]]
              temp_c = (unpacked[10] / 333.87) + 21.0
              mx, my, mz = [v * MAG_SCALE for v in unpacked[11:14]]

              # In mỗi 10 gói (10Hz trên màn hình để dễ quan sát)
              if seq % 10 == 0:
                print(
                    f"[#{seq:06d} | {ts_ms:8d}ms] "
                    f"Acc(g): {ax:+6.2f}, {ay:+6.2f}, {az:+6.2f} | "
                    f"Gyr(dps): {gx:+7.1f}, {gy:+7.1f}, {gz:+7.1f} | "
                    f"Mag(uT): {mx:+6.1f}, {my:+6.1f}, {mz:+6.1f} | "
                    f"T: {temp_c:4.1f}C"
                )
            else:
              # Sai CRC -> dịch 1 byte tìm sync tiếp theo
              del buf[0]
      except ConnectionResetError:
        print("[-] Ket noi bi reset.")
      finally:
        conn.close()


if __name__ == "__main__":
  main()
