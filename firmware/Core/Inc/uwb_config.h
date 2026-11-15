#ifndef UWB_CONFIG_H
#define UWB_CONFIG_H

/* ====== CHỌN VAI TRÒ CHO BOARD NÀY (chỉ 1 dòng) ====== */
#define UWB_ROLE_TAG        0
#define UWB_ROLE_ANCHOR_N   1
#define UWB_ROLE_ANCHOR_R   2
#define UWB_ROLE            UWB_ROLE_ANCHOR_N

#define UWB_ANCHOR_NUMBER   4      /* R_ANCHOR = 1, N_ANCHOR = 2,3,4... (giữ như firmware cũ) */

/* ====== Chu kỳ phát (đo bằng đồng hồ DW1000, không phụ thuộc HSI của STM32) ====== */
#define UWB_HB_PERIOD_MS    150    /* R_ANCHOR heartbeat */
#define UWB_TAG_PERIOD_MS   250    /* TAG */

/* ====== Radio: 6.8 Mbps, preamble 128, channel 2, PRF 64M, smart power (sửa trong uwb_port.c) ====== */
#define UWB_ANT_DLY         16427
#define UWB_LEN_DATA        16     /* payload, chưa tính 2 byte CRC */

/* ====== CIR ====== */
#define UWB_CIR_SAMPLES     150
#define UWB_CIR_DATA_LEN    (UWB_CIR_SAMPLES * 4)      /* 600 */
#define UWB_CIR_BUF_LEN     (UWB_CIR_DATA_LEN + 1)     /* 601 (+1 byte dummy đầu buffer) */

/* ====== UART DMA ====== */
#define UWB_UART_TXBUF_SIZE 8192   /* phải là lũy thừa của 2, chứa được >= 2 frame CIR */
#define UWB_UART_CHUNK      64     /* giữ nhịp 64 byte + nghỉ 1.5 ms như pacedWrite cũ (để ESP32 không tràn FIFO) */
#define UWB_UART_GAP_US     1500

/* ====== Delayed TX ======
 * Đơn vị thời gian: hi32 của system time DW1000, 1 ms = 249600 đơn vị (khớp ví dụ 100 ms = 0x17CDC00 trong API Guide) */
#define UWB_HI32_PER_MS     249600UL
#define UWB_ARM_LEAD        (8UL   * UWB_HI32_PER_MS)  /* nạp lệnh phát khi còn <= 8 ms */
#define UWB_ARM_MIN         (800UL * UWB_HI32_PER_MS / 1000UL) /* còn < 0.8 ms thì coi như trễ */
#define UWB_GATE_MS         15     /* chỉ bắt đầu đọc giờ DW1000 khi còn ~15 ms (tránh đọc SPI liên tục) */
#define UWB_CIR_BUDGET_MS   70     /* R_ANCHOR: nếu HB đến hạn trong vòng này thì phát HB trước rồi mới đọc CIR */

#endif
