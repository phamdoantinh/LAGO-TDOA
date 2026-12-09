#ifndef UWB_UART_H
#define UWB_UART_H
#include <stdint.h>
#include "uwb_config.h"

extern volatile uint32_t g_uart_drop;   /* số frame bị bỏ vì ring đầy */

void uart_service(void);                        /* gọi thường xuyên trong main loop (uwb_poll() đã gọi sẵn) */
int  uart_write(const void *p, uint16_t n);     /* text/debug, không chặn */
int  uart_send_frame(uint8_t type, uint8_t anchor, uint32_t hRound, uint32_t tRound,
                     const uint8_t ts5[5], float fpPwr, float rxPwr,
                     const uint8_t *cir, uint16_t cirLen);  /* giao thức giống firmware Arduino cũ */
#endif
