#!/usr/bin/env python3
import socket
import struct
import threading
import time
import csv
import math
from datetime import datetime

# ================= CẤU HÌNH SERVER =================
HOST = "0.0.0.0"        # Lắng nghe trên mọi interface (bao gồm 192.168.2.104)
PORT = 5000             # Phải khớp với TCP_SERVER_PORT trên ESP32
CSV_FILENAME = f"uwb_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

# ================= ĐỊNH NGHĨA CẤU TRÚC GÓI TIN =================
SYNC_WORD = b'\x55\xAA'
HEADER_STRUCT = "<BBBBII5sffHH"  # 29 bytes chuẩn Little-Endian
HEADER_SIZE = struct.calcsize(HEADER_STRUCT)
DW1000_TIME_UNIT = 1.0 / (499.2e6 * 128.0)  # ~15.65e-12 giây (15.65 ps / tick)

csv_lock = threading.Lock()


def calc_xor_crc(data: bytes) -> int:
    """Tính CRC 1-byte bằng phép XOR toàn bộ chuỗi byte."""
    crc = 0
    for b in data:
        crc ^= b
    return crc


def init_csv(filename: str):
    """Tạo file CSV và ghi dòng tiêu đề."""
    with open(filename, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "Host_Time", "Client_IP", "Type", "Anchor_ID",
            "hRound", "tRound", "TS_Ticks", "TS_Seconds",
            "FP_Power_dBm", "RX_Power_dBm", "CIR_Len", "FP_Idx",
            "CIR_Complex_Samples"
        ])


def log_to_csv(row_data: list):
    """Ghi một dòng dữ liệu vào CSV an toàn đa luồng (Thread-safe)."""
    with csv_lock:
        with open(CSV_FILENAME, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row_data)


def dissect_and_print(pkt: bytes, client_ip: str):
    """Bóc tách (dissect) gói tin UART/TCP đã xác thực và in ra màn hình."""
    # 1. Giải nén 29 bytes Header
    (sync1, sync2, p_type, anchor, h_round, t_round,
     ts5, fp_pwr, rx_pwr, cir_len, fp_idx) = struct.unpack_from(HEADER_STRUCT, pkt, 0)

    # 2. Chuyển đổi Timestamp 40-bit (5 bytes Little-Endian) sang uint64
    ts_ticks = int.from_bytes(ts5, byteorder='little', signed=False)
    ts_sec = ts_ticks * DW1000_TIME_UNIT

    host_time = datetime.now().strftime('%H:%M:%S.%f')[:-3]
    type_str = "HEARTBEAT" if p_type == 0 else "TAG_BLINK" if p_type == 1 else f"UNKNOWN({p_type})"

    # 3. Giải nén CIR Payload nếu có (600 bytes = 150 mẫu * 4 bytes)
    cir_samples = []
    cir_summary = "Không có CIR"

    if cir_len > 0:
        cir_raw = pkt[HEADER_SIZE: HEADER_SIZE + cir_len]
        num_samples = cir_len // 4
        # Mỗi mẫu gồm int16 Real + int16 Imag (Little-Endian)
        unpacked_cir = struct.unpack(f"<{num_samples * 2}h", cir_raw)

        max_mag = 0.0
        max_sample_idx = 0
        for idx in range(num_samples):
            real = unpacked_cir[2 * idx]
            imag = unpacked_cir[2 * idx + 1]
            cir_samples.append((real, imag))
            mag = math.hypot(real, imag)
            if mag > max_mag:
                max_mag = mag
                max_sample_idx = idx

        # Lấy thử 3 mẫu đầu tiên để hiển thị nhanh trên Terminal
        preview = ", ".join([f"({r}{i:+d}j)" for r, i in cir_samples[:3]])
        cir_summary = (
            f"{num_samples} mẫu | Peak Mag: {max_mag:.1f} (tại mẫu #{max_sample_idx}, "
            f"CIR idx {fp_idx + max_sample_idx}) | Mẫu [0..2]: {preview} ..."
        )

    # 4. Hiển thị kết quả Dissect ra màn hình console
    print(f"[{host_time}] Từ {client_ip} | {type_str} (Len: {len(pkt)}B)")
    print(f"  ├─ Anchor ID : {anchor} | hRound: {h_round} | tRound: {t_round}")
    print(f"  ├─ Timestamp : {ts_ticks} ticks (~{ts_sec:.6f} s) | Raw: {ts5.hex(' ').upper()}")
    print(f"  ├─ Power     : FirstPath = {fp_pwr:.2f} dBm | RX = {rx_pwr:.2f} dBm")
    print(f"  └─ CIR Info  : cirLen = {cir_len}B, fp_idx = {fp_idx} | {cir_summary}")
    print("-" * 85)

    # 5. Lưu vào file CSV (chuỗi CIR được lưu dạng "real+imagj;..." để dễ parse bằng numpy/pandas)
    cir_str = ";".join([f"{r},{i}" for r, i in cir_samples]) if cir_samples else ""
    log_to_csv([
        host_time, client_ip, type_str, anchor,
        h_round, t_round, ts_ticks, f"{ts_sec:.9f}",
        f"{fp_pwr:.2f}", f"{rx_pwr:.2f}", cir_len, fp_idx,
        cir_str
    ])


def handle_client(conn: socket.socket, addr):
    """Luồng đọc dữ liệu liên tục từ một kết nối ESP32."""
    client_ip = f"{addr[0]}:{addr[1]}"
    print(f"[+] ESP32 đã kết nối từ: {client_ip}")
    buffer = bytearray()

    try:
        while True:
            chunk = conn.recv(4096)
            if not chunk:
                print(f"[-] ESP32 ({client_ip}) đã đóng kết nối.")
                break

            buffer.extend(chunk)

            # Quét và bóc tách các gói tin hoàn chỉnh trong buffer
            while len(buffer) >= HEADER_SIZE + 1:
                # 1. Tìm vị trí Sync Word (0x55 0xAA)
                sync_pos = buffer.find(SYNC_WORD)
                if sync_pos == -1:
                    # Giữ lại 1 byte cuối phòng trường hợp byte đó là 0x55
                    if buffer[-1] == 0x55:
                        buffer = buffer[-1:]
                    else:
                        buffer.clear()
                    break

                if sync_pos > 0:
                    print(f"[!] Bỏ qua {sync_pos} bytes rác trước Sync Word từ {client_ip}")
                    del buffer[:sync_pos]

                # Kiểm tra xem đã đủ 29 bytes Header chưa
                if len(buffer) < HEADER_SIZE:
                    break

                # 2. Đọc thử Header để biết độ dài cirLen
                (_, _, p_type, _, _, _, _, _, _, cir_len, _) = struct.unpack_from(HEADER_STRUCT, buffer, 0)

                # Kiểm tra tính hợp lệ của Header
                if cir_len not in (0, 600) or p_type not in (0, 1):
                    print(f"[!] Header sai lệch (type={p_type}, cirLen={cir_len}), dịch 2 bytes tìm Sync mới...")
                    del buffer[:2]
                    continue

                total_pkt_len = HEADER_SIZE + cir_len + 1  # 29 + cirLen + 1 byte CRC

                # Đợi nhận thêm nếu chưa đủ trọn vẹn cả gói
                if len(buffer) < total_pkt_len:
                    break

                # 3. Trích xuất toàn bộ gói tin và kiểm tra XOR CRC
                pkt = bytes(buffer[:total_pkt_len])
                calc_crc = calc_xor_crc(pkt[:-1])
                recv_crc = pkt[-1]

                if calc_crc == recv_crc:
                    dissect_and_print(pkt, client_ip)
                    del buffer[:total_pkt_len]
                else:
                    print(f"[!] Lỗi CRC từ {client_ip}! Tính được: 0x{calc_crc:02X}, Nhận được: 0x{recv_crc:02X}")
                    del buffer[:2]  # Bỏ qua Sync Word hiện tại để dò lại

    except ConnectionResetError:
        print(f"[!] Kết nối từ {client_ip} bị ngắt đột ngột (Connection reset).")
    finally:
        conn.close()


def main():
    init_csv(CSV_FILENAME)
    print("=" * 85)
    print(f" UWB TCP LOGGER & DISSECTOR ĐANG CHẠY TRÊN {HOST}:{PORT}")
    print(f" File log CSV: {CSV_FILENAME}")
    print("=" * 85)

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(8)  # Tối đa 8 Anchor kết nối đồng thời

    try:
        while True:
            conn, addr = server.accept()
            client_thread = threading.Thread(target=handle_client, args=(conn, addr), daemon=True)
            client_thread.start()
    except KeyboardInterrupt:
        print("\n[!] Đang dừng Server...")
    finally:
        server.close()


if __name__ == "__main__":
    main()
