#ifndef UWB_CONFIG_H
#define UWB_CONFIG_H

/* ====== CHỌN VAI TRÒ CHO BOARD NÀY (chỉ 1 dòng) ====== */
#define UWB_ROLE_TAG        0
#define UWB_ROLE_ANCHOR_N   1
#define UWB_ROLE_ANCHOR_R   2
#define UWB_ROLE            UWB_ROLE_ANCHOR_N

#define UWB_ANCHOR_NUMBER   4      /* R_ANCHOR = 1, N_ANCHOR = 2,3,4... (giữ như firmware cũ) */

/* ====== Chu kỳ phát (đo bằng đồng hồ DW1000, không phụ thuộc HSI của STM32) ======
 * Tag tự xếp lịch phát vào giữa 2 heartbeat (UWB_TAG_SYNC), khoảng hở = ƯCLN(HB, TAG) / 2.
 * 150 và 250 -> ƯCLN 50 ms -> tag luôn cách heartbeat gần nhất >= 25 ms.
 * Nếu đổi chu kỳ, nên giữ ƯCLN >= 20 ms. */
#define UWB_HB_PERIOD_MS    150    /* R_ANCHOR heartbeat */
#define UWB_TAG_PERIOD_MS   250    /* TAG */

/* ====== Profile radio ======
 * TẤT CẢ board (tag + mọi anchor) phải nạp CÙNG profile, khác profile là không nghe được nhau.
 *
 *   profile  tốc độ    preamble  PAC  SFD      thời gian 1 frame   độ nhạy (so với FAST, ước lượng)
 *   FAST     6.8 Mbps  128       8    chuẩn    ~0.19 ms            0 dB   (cấu hình cũ)
 *   MID      850 kbps  512       16   DW nsSFD ~0.76 ms            ~+6 dB
 *   LONG     110 kbps  1024      32   DW nsSFD ~2.9 ms             ~+10..12 dB
 *
 * +6 dB ~ gấp đôi tầm phát ngoài trời thoáng; trong nhà (suy hao mạnh hơn) thường được 1.5-1.7 lần.
 * Lưu ý: preamble dài hơn -> biên độ CIR lớn hơn (accumulator cộng nhiều symbol hơn), dữ liệu CIR
 * thu bằng profile mới khác thang đo so với dữ liệu cũ. Model học máy cần chuẩn hóa lại hoặc train lại. */
#define UWB_PROFILE_FAST    0
#define UWB_PROFILE_MID     1
#define UWB_PROFILE_LONG    2
#define UWB_PROFILE         UWB_PROFILE_LONG

/* ====== Công suất phát ======
 * Smart TX power chỉ tăng công suất cho frame ngắn (< 0.5 ms), tức chỉ có tác dụng với profile FAST.
 * Với MID/LONG, smart power rơi về mức thấp nhất (byte NORMAL) -> phải tắt và đặt công suất thủ công.
 *
 * Mỗi byte của thanh ghi TX_POWER: bit 7..5 = coarse gain (000 = 15 dB ... 110 = 0 dB, 111 = tắt),
 *                                  bit 4..0 = fine gain (0..31, bước 0.5 dB).
 *   0x67676767 : mức tham chiếu Decawave ch2/PRF64 (gain 11 dB, ~ giới hạn -41.3 dBm/MHz trên EVB1000)
 *   0x0A0A0A0A : gain 20 dB  (+9 dB so với tham chiếu)
 *   0x1F1F1F1F : gain 30.5 dB, tối đa (+19.5 dB). Vượt giới hạn phát xạ của quy chuẩn UWB và có thể
 *                làm méo phổ. Chỉ dùng trong lab / thử nghiệm. Nếu thấy tầm xa không tăng thêm hoặc
 *                sai số timestamp tăng, hạ xuống 0x0A0A0A0A. */
#if (UWB_PROFILE == UWB_PROFILE_FAST)
#define UWB_SMART_TXPOWER   1
#define UWB_TXPOWER         0x07274767UL   /* Bảng 7 API Guide, smart power BẬT, ch2 PRF64 */
#else
#define UWB_SMART_TXPOWER   0
#define UWB_TXPOWER         0x1F1F1F1FUL
#endif
#define UWB_TX_PGDLY        0xC2           /* PG_DELAY cho channel 2 */

/* Antenna delay hiệu chuẩn ở công suất cũ. Đổi công suất/profile có thể làm lệch vài cm (bias cố định
 * mỗi anchor), khối calibration offset phía server sẽ hấp thụ; muốn chính xác thì hiệu chuẩn lại. */
#define UWB_ANT_DLY         16427
#define UWB_LEN_DATA        16     /* payload, chưa tính 2 byte CRC */

/* ====== Định dạng payload (16 byte) ======
 * [0] loại frame (0 = heartbeat, 1 = tag), [1..4] round, [5] mã mạng, còn lại = 0.
 * Mã mạng giúp bỏ qua frame UWB lạ (thiết bị DW1000 khác trong phòng dùng cùng kênh/code). */
#define UWB_NET_ID_OFFSET   5
#define UWB_NET_ID          0xA5

/* ====== Tag: tránh va chạm với heartbeat ======
 * Log cũ cho thấy cứ 3 frame tag có 1 frame trùng giờ với heartbeat (150 và 250 ms khóa pha nhau),
 * frame đó mất ở mọi anchor (~20% tổng số frame tag và ~20% heartbeat).
 * Tag sẽ mở RX trong khoảng nghỉ giữa 2 lần phát để nghe heartbeat, rồi dời lịch phát vào giữa khe trống. */
#define UWB_TAG_SYNC            1
#define UWB_TAG_RESYNC_FRAMES   40      /* đã đồng bộ: cứ 40 frame (~10 s) nghe lại 1 lần */
#define UWB_TAG_SYNC_LOST_MS    30000   /* không nghe được HB trong 30 s -> coi như mất đồng bộ */
#define UWB_TAG_JITTER_MS       10      /* chưa đồng bộ được: lệch ngẫu nhiên +-10 ms mỗi chu kỳ để không khóa pha */

/* ====== Tự phục hồi ====== */
#define UWB_USE_IWDG            1       /* watchdog độc lập của STM32, ~3 s (tự dừng khi debug) */
#define UWB_RX_SILENCE_MS       2000    /* anchor N: không nhận được frame nào -> reset receiver */
#define UWB_REINIT_SILENCE_MS   10000   /* anchor N: vẫn im lặng -> khởi tạo lại DW1000 */
#define UWB_TX_STALL_MS         2000    /* tag / anchor R: không phát được frame nào -> khởi tạo lại DW1000 */
#define UWB_INIT_RETRIES        5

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
