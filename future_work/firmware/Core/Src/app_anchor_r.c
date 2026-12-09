#include "uwb_config.h"
#include "uwb_app.h"
#if UWB_ROLE == UWB_ROLE_ANCHOR_R
#include "uwb_port.h"
#include "uwb_uart.h"
#include "deca_regs.h"
#include <string.h>

static uwb_periodic_t hb;
static uint8_t  hb_frame[UWB_LEN_DATA];
static uint8_t  cir[UWB_CIR_BUF_LEN];
static uint32_t hb_round, last_hb_round;
static uint32_t last_tx_tick;       /* lần cuối phát HB thành công */

/* HB đã phát xong: báo lên UART bằng TX timestamp, rồi (tùy chọn) bật lại RX */
static void hb_sent(int restart_rx)
{
    g_uwb.tx_done = 0;
    hb.armed = 0;
    last_tx_tick = HAL_GetTick();

    uint8_t ts[5];
    memcpy(ts, g_uwb.tx_ts, 5);
    uart_send_frame(0, UWB_ANCHOR_NUMBER, hb_round, 0, ts, 0.0f, 0.0f, NULL, 0);
    last_hb_round = hb_round;
    hb_round++;
    HAL_GPIO_TogglePin(LED1_GPIO_Port, LED1_Pin);

    if (restart_rx) uwb_rx_start();
}

static void hb_try_arm(void)
{
    uwb_frame_build(hb_frame, 0, hb_round);           /* 0 = heartbeat */
    if (uwb_periodic_arm(&hb, hb_frame) < 0) {
        hb.armed = 0;
        uwb_rx_start();
    }
}

static void start_radio(void)
{
    uwb_periodic_start(&hb, UWB_HB_PERIOD_MS);
    uwb_rx_start();
    last_tx_tick = HAL_GetTick();
}

void uwb_app_init(void)
{
    uwb_wdg_start();
    if (uwb_init() != 0) Error_Handler();
    start_radio();
}

void uwb_app_loop(void)
{
    uwb_poll();

    if (g_uwb.tx_done) hb_sent(1);
    if (g_uwb.tx_fail) { g_uwb.tx_fail = 0; hb.armed = 0; uwb_rx_start(); }
    if (g_uwb.rx_fail) { g_uwb.rx_fail = 0; if (!hb.armed) uwb_rx_start(); }

    if (g_uwb.rx_ok) {
        g_uwb.rx_ok = 0;

        if (g_uwb.rx_data[0] != 1) { uwb_rx_start(); return; }   /* bỏ qua HB của anchor khác */

        uint32_t round, hr = last_hb_round;                      /* HB đứng trước tag này */
        uint8_t  ts[5];
        memcpy(&round, &g_uwb.rx_data[1], 4);
        memcpy(ts, g_uwb.rx_ts, 5);
        float fp = g_uwb.fp_dbm, rx = g_uwb.rx_dbm;

        /* Radio đang rảnh (RX tắt sau khi nhận xong), accumulator vẫn nguyên.
         * Nếu HB sắp đến hạn thì phát HB trước (đúng giờ), rồi mới đọc CIR (lâu). */
        if (!hb.armed) {
            int32_t rem = (int32_t)(hb.next_raw - dwt_readsystimestamphi32());
            if (rem > 0 && rem < (int32_t)(UWB_CIR_BUDGET_MS * UWB_HI32_PER_MS)) {
                for (uint8_t t = 0; t < 2 && !hb.armed; t++) hb_try_arm();   /* lần 1 trễ -> đồng bộ lại, lần 2 nạp được */
                uint32_t t0 = HAL_GetTick();
                while (hb.armed) {
                    uwb_poll();
                    if (g_uwb.tx_done) hb_sent(0);                           /* chưa bật RX, tránh ghi đè CIR */
                    else if (g_uwb.tx_fail) {
                        g_uwb.tx_fail = 0;
                        dwt_forcetrxoff();
                        dwt_write16bitoffsetreg(SYS_STATUS_ID, 3, (uint16_t)SYS_STATUS_TXERR);
                        hb.armed = 0;
                        break;
                    }
                    else if (HAL_GetTick() - t0 > 200) {
                        dwt_forcetrxoff();
                        dwt_write16bitoffsetreg(SYS_STATUS_ID, 3, (uint16_t)SYS_STATUS_TXERR);
                        hb.armed = 0;
                        break;
                    }
                }
            }
        }

        uwb_read_cir(cir);
        uwb_rx_start();
        uart_send_frame(1, UWB_ANCHOR_NUMBER, hr, round, ts, fp, rx, cir + 1, 600);
    }

    if (!hb.armed && uwb_periodic_due(&hb)) hb_try_arm();

    /* Tự phục hồi: HB phải ra mỗi 150 ms; quá UWB_TX_STALL_MS không phát được -> khởi tạo lại DW1000 */
    if ((HAL_GetTick() - last_tx_tick) > UWB_TX_STALL_MS) {
        if (uwb_reinit() != 0) Error_Handler();             /* lỗi hẳn -> treo -> watchdog reset MCU */
        start_radio();
    }
}
#endif
