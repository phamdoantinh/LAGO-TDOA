/* UART1 TX qua DMA + ring buffer. Không chặn main loop.
 * CubeMX cần: USART1_TX DMA (DMA1 Channel4, Normal, memory increment, byte),
 *             bật NVIC: DMA1 channel4 interrupt và USART1 global interrupt. */
#include "uwb_uart.h"
#include "uwb_port.h"
#include <string.h>

extern UART_HandleTypeDef huart1;
extern uint16_t g_cir_start_idx;

#define MASK (UWB_UART_TXBUF_SIZE - 1u)

static uint8_t           txbuf[UWB_UART_TXBUF_SIZE];
static volatile uint16_t head;        /* main ghi */
static volatile uint16_t tail;        /* ISR (TxCplt) tăng */
static volatile uint16_t inflight;    /* số byte DMA đang gửi, 0 = rảnh */
static volatile uint32_t last_done_us;
volatile uint32_t g_uart_drop;

static uint16_t used(void) { return (uint16_t)((head - tail) & MASK); }

static void push(const uint8_t *p, uint16_t n)
{
    uint16_t h = head;
    uint16_t first = (uint16_t)(UWB_UART_TXBUF_SIZE - h);
    if (first > n) first = n;
    memcpy(&txbuf[h], p, first);
    if (n > first) memcpy(txbuf, p + first, n - first);
    head = (uint16_t)((h + n) & MASK);
}

void uart_service(void)
{
    if (inflight || head == tail) return;
    if ((int32_t)(uwb_micros() - last_done_us) < (int32_t)UWB_UART_GAP_US) return;

    uint16_t n = used();
    uint16_t contiguous = (uint16_t)(UWB_UART_TXBUF_SIZE - tail);
    if (n > contiguous)     n = contiguous;
    if (n > UWB_UART_CHUNK) n = UWB_UART_CHUNK;

    inflight = n;
    if (HAL_UART_Transmit_DMA(&huart1, &txbuf[tail], n) != HAL_OK) inflight = 0;
}

void HAL_UART_TxCpltCallback(UART_HandleTypeDef *h)
{
    if (h->Instance != USART1) return;
    tail = (uint16_t)((tail + inflight) & MASK);
    inflight = 0;
    last_done_us = uwb_micros();
}

int uart_write(const void *p, uint16_t n)
{
    if (n > UWB_UART_TXBUF_SIZE - 1u - used()) { g_uart_drop++; return -1; }
    push((const uint8_t *)p, n);
    uart_service();
    return 0;
}

int uart_send_frame(uint8_t type, uint8_t anchor, uint32_t hRound, uint32_t tRound,
                    const uint8_t ts5[5], float fpPwr, float rxPwr,
                    const uint8_t *cir, uint16_t cirLen)
{
    uint8_t h[29];
    h[0] = 0x55; h[1] = 0xAA; h[2] = type; h[3] = anchor;
    memcpy(&h[4],  &hRound, 4);
    memcpy(&h[8],  &tRound, 4);
    memcpy(&h[12], ts5, 5);
    memcpy(&h[17], &fpPwr, 4);
    memcpy(&h[21], &rxPwr, 4);
    memcpy(&h[25], &cirLen, 2);
    memcpy(&h[27], &g_cir_start_idx, 2);

    uint8_t crc = 0;
    for (uint8_t i = 0; i < 29; i++) crc ^= h[i];
    for (uint16_t i = 0; i 	< cirLen; i++) crc ^= cir[i];

    uint32_t total = 29u + cirLen + 1u;
    if (total > UWB_UART_TXBUF_SIZE - 1u - used()) { g_uart_drop++; return -1; }

    push(h, 29);
    if (cirLen) push(cir, cirLen);
    push(&crc, 1);
    uart_service();
    return 0;
}
