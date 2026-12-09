#!/usr/bin/env python3
"""
Bộ giải mã UART STM32 DW1000 sử dụng cơ chế Sliding Window Bytearray.
Hỗ trợ:
- Heartbeat frame (30 byte)
- Tag CIR frame (630 byte: 29B header + 600B CIR + 1B CRC)
Hiển thị: RX Power, FP Power, FP Index, Round Heartbeat, Chu kỳ đo DW1000.
"""

import sys
import time
import struct
import argparse

try:
    import serial
except ImportError:
    serial = None

# Định dạng Header (29 byte):
# 0..1:   Sync 0x55 0xAA
# 2:      type (uint8)
# 3:      anchor (uint8)
# 4..7:   hRound (uint32)
# 8..11:  tRound (uint32)
# 12..16: ts5 (5 byte DW1000 timestamp)
# 17..20: fpPwr (float32)
# 21..24: rxPwr (float32)
# 25..26: cirLen (uint16)
# 27..28: g_cir_start_idx (uint16)
HEADER_SIZE = 29
HEADER_STRUCT = "<BBBBII5sffHH"
DW1000_TICK_SEC = 1.0 / (499.2e6 * 128.0)  # ~15.65 ps


def parse_rx_buffer(rx_buf: bytearray):
    """
    Quét cửa sổ trượt trên rx_buf theo đúng 5 bước.
    Trả về danh sách các gói tin hợp lệ (bytes).
    """
    valid_packets = []

    while True:
        # Bước 1: Tìm '0x55 0xAA' đầu tiên
        pos = rx_buf.find(b"\x55\xAA")
        if pos == -1:
            if len(rx_buf) > 0 and rx_buf[-1] == 0x55:
                del rx_buf[:-1]
            else:
                rx_buf.clear()
            break

        if pos > 0:
            del rx_buf[:pos]

        if len(rx_buf) < HEADER_SIZE:
            break

        # Bước 2: Peek Header (không xóa rx_buf)
        pkt_type = rx_buf[2]
        anchor_id = rx_buf[3]
        cir_len = struct.unpack_from("<H", rx_buf, 25)[0]

        is_hb = (pkt_type == 0 and (1 <= anchor_id <= 8) and cir_len == 0)
        is_tag = (pkt_type == 1 and (1 <= anchor_id <= 8) and cir_len == 600)

        if not (is_hb or is_tag):
            # 0x55 0xAA giả trong CIR -> Trượt 1 byte quét tiếp
            del rx_buf[0]
            continue

        # Bước 3: Kiểm tra độ dài toàn gói
        total_len = HEADER_SIZE + cir_len + 1  # 29 header + cir + 1 CRC
        if len(rx_buf) < total_len:
            break

        # Bước 4: Kiểm tra XOR CRC (STM32 tính từ byte 0 đến trước byte CRC)
        recv_crc = rx_buf[total_len - 1]
        calc_crc = 0
        for b in rx_buf[:total_len - 1]:
            calc_crc ^= b

        if calc_crc != recv_crc:
            del rx_buf[0]
            continue

        # Bước 5: CRC đúng -> Cắt gói tin & giải phóng buffer
        valid_packets.append(bytes(rx_buf[:total_len]))
        del rx_buf[:total_len]

    return valid_packets


def unpack_packet(pkt: bytes):
    """Giải mã gói tin 29 byte header + CIR payload."""
    sync1, sync2, p_type, anchor_id, h_round, t_round, ts5, fp_pwr, rx_pwr, cir_len, fp_idx = struct.unpack_from(
        HEADER_STRUCT, pkt, 0
    )
    ts40 = ts5[0] | (ts5[1] << 8) | (ts5[2] << 16) | (ts5[3] << 24) | (ts5[4] << 32)

    cir_samples = []
    if cir_len >= 4:
        cir_bytes = pkt[HEADER_SIZE:HEADER_SIZE + cir_len]
        num_samples = cir_len // 4
        for i in range(num_samples):
            real, imag = struct.unpack_from("<hh", cir_bytes, i * 4)
            cir_samples.append((real, imag))

    return {
        "type": p_type,
        "anchor": anchor_id,
        "h_round": h_round,
        "t_round": t_round,
        "ts40": ts40,
        "fp_pwr": fp_pwr,
        "rx_pwr": rx_pwr,
        "cir_len": cir_len,
        "fp_idx": fp_idx,
        "cir_samples": cir_samples,
    }


def main():
    parser = argparse.ArgumentParser(description="UWB UART Stream Parser")
    parser.add_argument("--port", default="/dev/ttyUSB0", help="Cổng Serial (mặc định: /dev/ttyUSB0)")
    parser.add_argument("--baud", type=int, default=115200, help="Baudrate (mặc định: 115200)")
    args = parser.parse_args()

    if serial is None:
        print("[LỖI] Chưa cài đặt thư viện 'pyserial'. Vui lòng chạy: pip install pyserial")
        sys.exit(1)

    try:
        ser = serial.Serial(args.port, baudrate=args.baud, timeout=0.01)
    except Exception as e:
        print(f"[LỖI] Không thể mở cổng {args.port}: {e}")
        sys.exit(1)

    print(f"[*] Đang lắng nghe trên {args.port} ({args.baud} bps)...")
    print("-" * 80)

    rx_buf = bytearray()
    last_hb_ts40 = None
    last_hb_pc_time = None

    try:
        while True:
            waiting = ser.in_waiting
            chunk = ser.read(waiting if waiting > 0 else 64)
            if chunk:
                rx_buf.extend(chunk)

            packets = parse_rx_buffer(rx_buf)
            for pkt in packets:
                data = unpack_packet(pkt)
                now_pc = time.perf_counter()

                if data["type"] == 0:
                    # Heartbeat Frame
                    dw_period_str = "N/A"
                    host_period_str = "N/A"

                    if last_hb_ts40 is not None:
                        dt_ticks = (data["ts40"] - last_hb_ts40) & 0xFFFFFFFFFF
                        dt_ms = dt_ticks * DW1000_TICK_SEC * 1000.0
                        dw_period_str = f"{dt_ms:8.3f} ms"

                    if last_hb_pc_time is not None:
                        dt_pc_ms = (now_pc - last_hb_pc_time) * 1000.0
                        host_period_str = f"{dt_pc_ms:8.2f} ms"

                    last_hb_ts40 = data["ts40"]
                    last_hb_pc_time = now_pc

                    print(f"[HB ] Anchor: {data['anchor']} | Round: {data['h_round']:6d} | "
                          f"DW Period: {dw_period_str} | Host Period: {host_period_str}")

                elif data["type"] == 1:
                    # Tag Frame (chứa CIR)
                    print(f"[TAG] Anchor: {data['anchor']} | HB_Rnd: {data['h_round']:6d} | "
                          f"Tag_Rnd: {data['t_round']:6d} | RX: {data['rx_pwr']:6.2f} dBm | "
                          f"FP: {data['fp_pwr']:6.2f} dBm | FP_Idx: {data['fp_idx']:4d} | CIR: {data['cir_len']}B")

    except KeyboardInterrupt:
        print("\n[*] Đã dừng chương trình.")
    finally:
        ser.close()


if __name__ == "__main__":
    main()
