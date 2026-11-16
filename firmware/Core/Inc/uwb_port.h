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
    volatile uint8_t rx_fail;               /* lỗi RX / timeout / sai độ dài / sai mã mạng -> cần bật lại RX */
    uint8_t  tx_ts[5];                      /* TX timestamp (đã gồm antenna delay) */
    uint8_t  rx_ts[5];                      /* RX timestamp */
    uint8_t  rx_data[UWB_LEN_DATA];
    float    fp_dbm, rx_dbm;
    float    clk_ppm;                       /* lệch đồng hồ so với bên phát (chỉ để xem bằng debugger) */
} uwb_evt_t;

extern uwb_evt_t g_uwb;
extern volatile uint32_t g_uwb_late;        /* số lần phải đồng bộ lại lịch phát (xem bằng debugger, LED2 cũng đảo) */
extern volatile uint32_t g_uwb_reinit;      /* số lần phải khởi tạo lại DW1000 */
extern volatile uint32_t g_uwb_rxreset;     /* số lần reset receiver vì im lặng quá lâu */
extern volatile uint32_t g_uwb_foreign;     /* số frame lạ bị bỏ (sai độ dài / sai mã mạng) */
extern uint16_t g_cir_start_idx;

int      uwb_init(void);                    /* 0 = OK (đã thử lại UWB_INIT_RETRIES lần) */
int      uwb_reinit(void);                  /* reset cứng + khởi tạo lại, xóa cờ sự kiện */
void     uwb_poll(void);                    /* kiểm tra chân IRQ -> dwt_isr(); chạy uart_service(); nuôi watchdog */
void     uwb_rx_start(void);
void     uwb_rx_reset(void);                /* tắt + reset khối RX rồi bật lại */
void     uwb_read_cir(uint8_t *buf);        /* buf >= UWB_CIR_BUF_LEN, dữ liệu bắt đầu từ buf[1] */
uint32_t uwb_micros(void);
uint32_t uwb_rand(void);
uint32_t uwb_rx_hi32(void);                 /* hi32 của RX timestamp frame vừa nhận */
void     uwb_frame_build(uint8_t *frame, uint8_t type, uint32_t round);
void     uwb_wdg_start(void);
void     uwb_wdg_kick(void);

/* Lịch phát tuần hoàn bằng delayed TX */
typedef struct {
    uint32_t period_ms;
    uint32_t period_hi32;
    uint32_t next_raw;     /* giờ DW1000 (hi32, chưa cộng antenna delay) của lần phát kế tiếp */
    uint32_t gate_tick;    /* HAL tick; trước mốc này chưa cần đọc giờ DW1000 */
    uint32_t jitter_hi32;  /* lệch ngẫu nhiên tối đa (+-) cộng vào mỗi chu kỳ, 0 = tắt */
    uint8_t  armed;        /* đã nạp lệnh phát, đang chờ TXFRS */
} uwb_periodic_t;

void uwb_periodic_start(uwb_periodic_t *p, uint32_t period_ms);
int  uwb_periodic_due(uwb_periodic_t *p);                           /* 1 = nên nạp lệnh phát ngay */
int  uwb_periodic_arm(uwb_periodic_t *p, const uint8_t *frame);     /* 0 = OK, -1 = trễ (đã đồng bộ lại, radio không đổi), -2 = trễ và radio đã bị tắt */
/* Dời lần phát kế tiếp sao cho (next - ref) mod grid == offset. Chỉ gọi khi chưa armed. */
void uwb_periodic_align(uwb_periodic_t *p, uint32_t ref_hi32, uint32_t grid_hi32, uint32_t offset_hi32);

#endif
