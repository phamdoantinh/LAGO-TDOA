#ifndef UWB_PORT_H
#define UWB_PORT_H
#include <stdint.h>
#include "main.h"
#include "deca_device_api.h"
#include "uwb_config.h"
#include "deca_regs.h"
/* Kết quả sự kiện do callback của driver điền (callback chạy trong uwb_poll(), tức trong main loop) */
typedef struct {
    volatile uint8_t tx_done;
    volatile uint8_t tx_fail;
    volatile uint8_t rx_ok;
    volatile uint8_t rx_fail;               /* lỗi RX / timeout / sai độ dài -> cần bật lại RX */
    uint8_t  tx_ts[5];                      /* TX timestamp (đã gồm antenna delay) */
    uint8_t  rx_ts[5];                      /* RX timestamp */
    uint8_t  rx_data[UWB_LEN_DATA];
    float    fp_dbm, rx_dbm;
} uwb_evt_t;

extern uwb_evt_t g_uwb;
extern volatile uint32_t g_uwb_late;        /* số lần phải đồng bộ lại lịch phát (xem bằng debugger, LED2 cũng đảo) */
extern uint16_t g_cir_start_idx;

int      uwb_init(void);                    /* 0 = OK */
void     uwb_poll(void);                    /* kiểm tra chân IRQ -> dwt_isr(); đồng thời chạy uart_service() */
void     uwb_rx_start(void);
void     uwb_read_cir(uint8_t *buf);        /* buf >= UWB_CIR_BUF_LEN, dữ liệu bắt đầu từ buf[1] */
uint32_t uwb_micros(void);

/* Lịch phát tuần hoàn bằng delayed TX */
typedef struct {
    uint32_t period_ms;
    uint32_t period_hi32;
    uint32_t next_raw;     /* giờ DW1000 (hi32, chưa cộng antenna delay) của lần phát kế tiếp */
    uint32_t gate_tick;    /* HAL tick; trước mốc này chưa cần đọc giờ DW1000 */
    uint8_t  armed;        /* đã nạp lệnh phát, đang chờ TXFRS */
} uwb_periodic_t;

void uwb_periodic_start(uwb_periodic_t *p, uint32_t period_ms);
int  uwb_periodic_due(uwb_periodic_t *p);                           /* 1 = nên nạp lệnh phát ngay */
int  uwb_periodic_arm(uwb_periodic_t *p, const uint8_t *frame);     /* 0 = OK, -1 = trễ (đã đồng bộ lại, radio không đổi), -2 = trễ và radio đã bị tắt */

#endif
