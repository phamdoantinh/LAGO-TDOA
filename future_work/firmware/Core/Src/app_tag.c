#include "uwb_config.h"
#include "uwb_app.h"
#if UWB_ROLE == UWB_ROLE_TAG
#include "uwb_port.h"
#include "uwb_uart.h"
#include <stdio.h>
#include <string.h>

/* Tag phát blink theo chu kỳ UWB_TAG_PERIOD_MS.
 *
 * Tránh va chạm với heartbeat (UWB_TAG_SYNC):
 *   HB phát mỗi 150 ms, tag mỗi 250 ms -> mọi mốc phát đều nằm trên lưới ƯCLN = 50 ms.
 *   Nếu tag đặt pha ở giữa ô lưới (lệch 25 ms so với HB) thì không bao giờ trùng HB.
 *   Sau khi phát xong, tag mở RX trong khoảng nghỉ, nghe 1 heartbeat, lấy RX timestamp làm mốc
 *   rồi dời lần phát kế tiếp cho đúng pha. Đồng hồ trôi vài ppm nên chỉ cần nghe lại mỗi ~10 s.
 *   Khi chưa nghe được HB (ngoài tầm R anchor), tag cộng lệch ngẫu nhiên +-UWB_TAG_JITTER_MS mỗi chu kỳ
 *   để không bị khóa pha trùng HB trong thời gian dài. */

static uwb_periodic_t per;
static uint8_t  frame[UWB_LEN_DATA];
static uint32_t tag_round;
static uint32_t last_tx_tick;

#if UWB_TAG_SYNC
static uint8_t  listening;          /* đang mở RX chờ heartbeat */
static uint8_t  synced;
static uint32_t last_sync_tick;
static uint32_t frames_since_sync;
static uint32_t grid_hi32, offset_hi32;
volatile uint32_t g_tag_syncs;      /* số lần căn pha thành công (xem bằng debugger) */

static uint32_t gcd_u32(uint32_t a, uint32_t b)
{
    while (b) { uint32_t t = a % b; a = b; b = t; }
    return a;
}

static void set_synced(uint8_t s)
{
    synced = s;
    per.jitter_hi32 = s ? 0 : (uint32_t)UWB_TAG_JITTER_MS * UWB_HI32_PER_MS;
}
#endif

static void start_schedule(void)
{
    uwb_periodic_start(&per, UWB_TAG_PERIOD_MS);
#if UWB_TAG_SYNC
    listening = 0;
    set_synced(0);                  /* lịch mới có pha ngẫu nhiên -> phải căn lại */
#endif
    last_tx_tick = HAL_GetTick();
}

void uwb_app_init(void)
{
    uwb_wdg_start();
    if (uwb_init() != 0) Error_Handler();
#if UWB_TAG_SYNC
    grid_hi32   = gcd_u32(UWB_TAG_PERIOD_MS, UWB_HB_PERIOD_MS) * UWB_HI32_PER_MS;
    offset_hi32 = (grid_hi32 / 2) & 0xFFFFFFFEUL;
#endif
    uart_write("### TAG ready\r\n", 15);
    start_schedule();
}

void uwb_app_loop(void)
{
    uwb_poll();

    if (g_uwb.tx_done) {
        g_uwb.tx_done = 0;
        per.armed = 0;
        last_tx_tick = HAL_GetTick();
        char s[48];
        int n = snprintf(s, sizeof s, "TX,%lu,%02X%02X%02X%02X%02X\r\n", (unsigned long)tag_round,
                         g_uwb.tx_ts[4], g_uwb.tx_ts[3], g_uwb.tx_ts[2], g_uwb.tx_ts[1], g_uwb.tx_ts[0]);
        uart_write(s, (uint16_t)n);
        tag_round++;
        HAL_GPIO_TogglePin(LED1_GPIO_Port, LED1_Pin);

#if UWB_TAG_SYNC
        if (synced && (HAL_GetTick() - last_sync_tick) > UWB_TAG_SYNC_LOST_MS) set_synced(0);
        if (!synced || ++frames_since_sync >= UWB_TAG_RESYNC_FRAMES) {
            listening = 1;
            g_uwb.rx_ok = g_uwb.rx_fail = 0;
            uwb_rx_start();         /* RX sẽ bị tắt tự động khi nạp lệnh phát kế tiếp */
        }
#endif
    }

    if (g_uwb.tx_fail) g_uwb.tx_fail = 0;   /* trễ lịch: uwb_periodic_arm đã tự đồng bộ lại */

#if UWB_TAG_SYNC
    if (listening) {
        if (g_uwb.rx_fail) { g_uwb.rx_fail = 0; uwb_rx_start(); }
        if (g_uwb.rx_ok) {
            g_uwb.rx_ok = 0;
            if (g_uwb.rx_data[0] == 0) {                     /* heartbeat của R anchor */
                listening = 0;                               /* radio đã về IDLE sau khi nhận */
                uwb_periodic_align(&per, uwb_rx_hi32(), grid_hi32, offset_hi32);
                set_synced(1);
                last_sync_tick = HAL_GetTick();
                frames_since_sync = 0;
                g_tag_syncs++;
            } else {
                uwb_rx_start();
            }
        }
    }
#endif

    if (uwb_periodic_due(&per)) {
#if UWB_TAG_SYNC
        listening = 0;                                       /* uwb_periodic_arm() sẽ tắt RX */
#endif
        uwb_frame_build(frame, 1, tag_round);                /* 1 = frame của tag */
        uwb_periodic_arm(&per, frame);                       /* trễ thì tự đồng bộ lại, vòng sau thử tiếp */
    }

    /* Tự phục hồi: không phát được frame nào trong UWB_TX_STALL_MS -> khởi tạo lại DW1000 */
    if ((HAL_GetTick() - last_tx_tick) > UWB_TX_STALL_MS) {
        if (uwb_reinit() != 0) Error_Handler();             /* lỗi hẳn -> treo -> watchdog reset MCU */
        start_schedule();
    }
}
#endif
