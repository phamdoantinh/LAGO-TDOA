#include "uwb_config.h"
#include "uwb_app.h"
#if UWB_ROLE == UWB_ROLE_ANCHOR_N
#include "uwb_port.h"
#include "uwb_uart.h"
#include <string.h>

static uint8_t  cir[UWB_CIR_BUF_LEN];
static uint32_t last_hb_round;
static uint32_t last_rx_tick;       /* lần cuối nhận được frame hợp lệ */
static uint32_t last_reset_tick;    /* lần cuối reset receiver */

void uwb_app_init(void)
{
    uwb_wdg_start();
    if (uwb_init() != 0) Error_Handler();
    uwb_rx_start();
    last_rx_tick = last_reset_tick = HAL_GetTick();
}

/* HB đến mỗi 150 ms, nên im lặng vài giây là bất thường (receiver kẹt sau lỗi, DW1000 sụt áp...) */
static void watchdog_radio(void)
{
    uint32_t now = HAL_GetTick();
    if ((now - last_rx_tick) > UWB_REINIT_SILENCE_MS) {
        if (uwb_reinit() != 0) Error_Handler();             /* lỗi hẳn -> treo -> watchdog reset MCU */
        uwb_rx_start();
        last_rx_tick = last_reset_tick = HAL_GetTick();
    } else if ((now - last_rx_tick) > UWB_RX_SILENCE_MS && (now - last_reset_tick) > UWB_RX_SILENCE_MS) {
        uwb_rx_reset();
        last_reset_tick = now;
    }
}

void uwb_app_loop(void)
{
    uwb_poll();

    if (g_uwb.rx_fail) { g_uwb.rx_fail = 0; uwb_rx_start(); }

    if (g_uwb.rx_ok) {
        g_uwb.rx_ok = 0;
        last_rx_tick = HAL_GetTick();

        uint8_t  type = g_uwb.rx_data[0];
        uint32_t round;
        uint8_t  ts[5];
        memcpy(&round, &g_uwb.rx_data[1], 4);
        memcpy(ts, g_uwb.rx_ts, 5);
        float fp = g_uwb.fp_dbm, rx = g_uwb.rx_dbm;

        if (type == 0) {                                   /* heartbeat */
            uwb_rx_start();                                /* bật lại RX ngay */
            last_hb_round = round;
            uart_send_frame(0, UWB_ANCHOR_NUMBER, round, 0, ts, fp, rx, NULL, 0);
        } else if (type == 1) {                            /* tag blink */
            uwb_read_cir(cir);                             /* RX đang tắt nên accumulator còn nguyên */
            uwb_rx_start();
            uart_send_frame(1, UWB_ANCHOR_NUMBER, last_hb_round, round, ts, fp, rx, cir + 1, 600);
        } else {
            uwb_rx_start();
            return;
        }
        HAL_GPIO_TogglePin(LED1_GPIO_Port, LED1_Pin);
    }

    watchdog_radio();
}
#endif
