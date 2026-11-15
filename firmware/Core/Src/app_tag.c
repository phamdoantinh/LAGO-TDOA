#include "uwb_config.h"
#include "uwb_app.h"
#if UWB_ROLE == UWB_ROLE_TAG
#include "uwb_port.h"
#include "uwb_uart.h"
#include <stdio.h>
#include <string.h>

static uwb_periodic_t per;
static uint8_t  frame[UWB_LEN_DATA];
static uint32_t tag_round;

void uwb_app_init(void)
{
    if (uwb_init() != 0) Error_Handler();
    uart_write("### TAG ready\r\n", 15);
    uwb_periodic_start(&per, UWB_TAG_PERIOD_MS);
}

void uwb_app_loop(void)
{
    uwb_poll();

    if (g_uwb.tx_done) {
        g_uwb.tx_done = 0;
        per.armed = 0;
        char s[48];
        int n = snprintf(s, sizeof s, "TX,%lu,%02X%02X%02X%02X%02X\r\n", (unsigned long)tag_round,
                         g_uwb.tx_ts[4], g_uwb.tx_ts[3], g_uwb.tx_ts[2], g_uwb.tx_ts[1], g_uwb.tx_ts[0]);
        uart_write(s, (uint16_t)n);
        tag_round++;
        HAL_GPIO_TogglePin(LED1_GPIO_Port, LED1_Pin);
    }

    if (uwb_periodic_due(&per)) {
        memset(frame, 0, sizeof frame);
        frame[0] = 1;                              /* 1 = frame của tag */
        memcpy(frame + 1, &tag_round, 4);
        uwb_periodic_arm(&per, frame);             /* trễ thì tự đồng bộ lại, vòng sau thử tiếp */
    }
}
#endif
