/* Port layer + khởi tạo DW1000 + lịch phát delayed TX (STM32F1 HAL, decadriver API 2.7) */
#include "uwb_port.h"
#include "uwb_uart.h"
#include "deca_regs.h"
#include <math.h>
#include <string.h>

extern SPI_HandleTypeDef hspi1;

uwb_evt_t g_uwb;
volatile uint32_t g_uwb_late;
uint16_t g_cir_start_idx;

/* ---------------- Cấu hình radio ---------------- */
static dwt_config_t cfg = {
    2,               /* Channel */
    DWT_PRF_64M,     /* PRF */
    DWT_PLEN_128,    /* Preamble length */
    DWT_PAC8,        /* PAC */
    9, 9,            /* TX / RX preamble code */
    0,               /* nsSFD */
    DWT_BR_6M8,      /* 6.8 Mbps */
    DWT_PHRMODE_STD,
    (128 + 1 + 8 - 8) /* SFD timeout = preamble + 1 + SFD - PAC */
};

/* Bảng 7 API Guide (smart power BẬT), channel 2, PRF 64M: 0x07274767
 * byte: BOOSTP125 | BOOSTP250 | BOOSTP500 | NORMAL. Preamble 128 -> frame ~170-180 us nên chip dùng byte BOOSTP250 (+6 dB).
 * Giá trị của Decawave chọn cho EVB1000, board của bạn có thể cần chỉnh lại. */
static dwt_txconfig_t txcfg = { 0xC2, 0x07274767UL };   /* PGdly ch2 = 0xC2 (Bảng 5) */

/* ---------------- Port SPI cho driver ---------------- */
int writetospi(uint16_t headerLength, const uint8_t *headerBuffer,
               uint32_t bodyLength, const uint8_t *bodyBuffer)
{
    HAL_GPIO_WritePin(DW_NSS_GPIO_Port, DW_NSS_Pin, GPIO_PIN_RESET);
    HAL_SPI_Transmit(&hspi1, (uint8_t *)headerBuffer, headerLength, HAL_MAX_DELAY);
    if (bodyLength > 0)
        HAL_SPI_Transmit(&hspi1, (uint8_t *)bodyBuffer, bodyLength, HAL_MAX_DELAY);
    HAL_GPIO_WritePin(DW_NSS_GPIO_Port, DW_NSS_Pin, GPIO_PIN_SET);
    return 0;
}

int readfromspi(uint16_t headerLength, const uint8_t *headerBuffer,
                uint32_t readlength, uint8_t *readBuffer)
{
    HAL_GPIO_WritePin(DW_NSS_GPIO_Port, DW_NSS_Pin, GPIO_PIN_RESET);
    HAL_SPI_Transmit(&hspi1, (uint8_t *)headerBuffer, headerLength, HAL_MAX_DELAY);
    HAL_SPI_Receive(&hspi1, readBuffer, readlength, HAL_MAX_DELAY);
    HAL_GPIO_WritePin(DW_NSS_GPIO_Port, DW_NSS_Pin, GPIO_PIN_SET);
    return 0;
}

/* Không dùng ngắt EXTI (polling chân IRQ trong main loop) nên không cần khóa */
decaIrqStatus_t decamutexon(void) { return 0; }
void decamutexoff(decaIrqStatus_t s) { (void)s; }
void deca_sleep(unsigned int time_ms) { HAL_Delay(time_ms); }

static void spi_rate(uint32_t presc)
{
    hspi1.Init.BaudRatePrescaler = presc;
    HAL_SPI_Init(&hspi1);
}

/* RSTn của DW1000: chỉ kéo xuống 0 rồi thả nổi, KHÔNG kéo lên 1 */
static void dw_reset(void)
{
    GPIO_InitTypeDef g = {0};
    g.Pin = DW_RESET_Pin;
    g.Mode = GPIO_MODE_OUTPUT_OD;
    g.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_Init(DW_RESET_GPIO_Port, &g);
    HAL_GPIO_WritePin(DW_RESET_GPIO_Port, DW_RESET_Pin, GPIO_PIN_RESET);
    HAL_Delay(2);
    g.Mode = GPIO_MODE_INPUT;
    g.Pull = GPIO_NOPULL;
    HAL_GPIO_Init(DW_RESET_GPIO_Port, &g);
    HAL_Delay(5);
}

/* ---------------- micros() từ SysTick ---------------- */
uint32_t uwb_micros(void)
{
    uint32_t ms, val;
    do { ms = HAL_GetTick(); val = SysTick->VAL; } while (ms != HAL_GetTick());
    return ms * 1000u + (SysTick->LOAD - val) / (SystemCoreClock / 1000000u);
}

/* ---------------- Callback của driver ---------------- */
static void cb_tx(const dwt_cb_data_t *cb)
{
    (void)cb;
    dwt_readtxtimestamp(g_uwb.tx_ts);
    g_uwb.tx_done = 1;
}

static void cb_rxok(const dwt_cb_data_t *cb)
{
    if (cb->datalength != UWB_LEN_DATA + 2) { g_uwb.rx_fail = 1; return; }   /* không phải frame của hệ thống */

    dwt_readrxdata(g_uwb.rx_data, UWB_LEN_DATA, 0);
    dwt_readrxtimestamp(g_uwb.rx_ts);

    /* RX power / FP power theo User Manual 4.7.1-4.7.2 (chưa hiệu chỉnh vùng > -88 dBm như thư viện thotro) */
    dwt_rxdiag_t d;
    dwt_readdiagnostics(&d);
    float n  = (float)d.rxPreamCount; if (n < 1.0f) n = 1.0f;
    float c  = (float)d.maxGrowthCIR; if (c < 1.0f) c = 1.0f;
    float f1 = d.firstPathAmp1, f2 = d.firstPathAmp2, f3 = d.firstPathAmp3;
    float f  = f1 * f1 + f2 * f2 + f3 * f3; if (f < 1.0f) f = 1.0f;
    const float A = 121.74f;   /* PRF 64 MHz (PRF 16 MHz: 113.77) */
    g_uwb.rx_dbm = 10.0f * log10f(c * 131072.0f / (n * n)) - A;
    g_uwb.fp_dbm = 10.0f * log10f(f / (n * n)) - A;

    g_uwb.rx_ok = 1;
}

static void cb_rxfail(const dwt_cb_data_t *cb) { (void)cb; g_uwb.rx_fail = 1; }

/* ---------------- API ---------------- */
int uwb_init(void)
{
    HAL_GPIO_WritePin(DW_NSS_GPIO_Port, DW_NSS_Pin, GPIO_PIN_SET);
    dw_reset();

    spi_rate(SPI_BAUDRATEPRESCALER_4);                 /* <= 3 MHz khi init */
    if (dwt_initialise(DWT_LOADUCODE) == DWT_ERROR) return -1;
    spi_rate(SPI_BAUDRATEPRESCALER_2);

    dwt_configure(&cfg);
    dwt_setsmarttxpower(1);
    dwt_configuretxrf(&txcfg);
    dwt_setrxantennadelay(UWB_ANT_DLY);
    dwt_settxantennadelay(UWB_ANT_DLY);

    dwt_setcallbacks(cb_tx, cb_rxok, cb_rxfail, cb_rxfail);
    dwt_setinterrupt(DWT_INT_TFRS | DWT_INT_RFCG | DWT_INT_RFTO | DWT_INT_RXPTO |
                     DWT_INT_RPHE | DWT_INT_RFCE | DWT_INT_RFSL | DWT_INT_SFDT, 2);
    return 0;
}

void uwb_poll(void)
{
    uart_service();
    for (uint8_t i = 0; i < 4 && HAL_GPIO_ReadPin(DW_IRQ_GPIO_Port, DW_IRQ_Pin) == GPIO_PIN_SET; i++)
        dwt_isr();
    /* Nếu không bao giờ thấy sự kiện: thay điều kiện chân IRQ bằng dwt_checkirq() */
}

void uwb_rx_start(void)
{
    dwt_forcetrxoff();
    dwt_rxenable(DWT_START_RX_IMMEDIATE);
}

void uwb_read_cir(uint8_t *buf)
{
    /* Đọc index của First Path (10.6 fixed-point -> dịch phải 6 bit) */
    uint16_t fp_raw = dwt_read16bitoffsetreg(RX_TIME_ID, RX_TIME_FP_INDEX_OFFSET);
    int16_t fp_int = (int16_t)(fp_raw >> 6);

    /* Điểm bắt đầu: fp_int - 49 (để lấy ~50 mẫu trước FP và ~100 mẫu sau FP) */
    int16_t start_idx = fp_int - 49;
    if (start_idx < 0) start_idx = 0;
    if (start_idx > (1016 - 150)) start_idx = 1016 - 150;

    g_cir_start_idx = (uint16_t)start_idx;

    /* Đọc 601 byte: 1 byte dummy + 600 byte data (150 mẫu * 4 byte) */
    dwt_readaccdata(buf, 601, (uint16_t)(start_idx * 4));
}

/* ---------------- Lịch phát tuần hoàn ---------------- */
void uwb_periodic_start(uwb_periodic_t *p, uint32_t period_ms)
{
    p->period_ms   = period_ms;
    p->period_hi32 = period_ms * UWB_HI32_PER_MS;          /* chẵn nên bit thấp bị bỏ không ảnh hưởng */
    p->armed       = 0;
    p->next_raw    = (dwt_readsystimestamphi32() + 20UL * UWB_HI32_PER_MS) & 0xFFFFFFFEUL;
    p->gate_tick   = HAL_GetTick();
}

int uwb_periodic_due(uwb_periodic_t *p)
{
    if (p->armed) return 0;
    if ((int32_t)(HAL_GetTick() - p->gate_tick) < 0) return 0;
    int32_t rem = (int32_t)(p->next_raw - dwt_readsystimestamphi32());
    return rem <= (int32_t)UWB_ARM_LEAD;
}

static void resync(uwb_periodic_t *p)
{
    g_uwb_late++;
    HAL_GPIO_TogglePin(LED2_GPIO_Port, LED2_Pin);
    /* Xóa cờ lỗi HPDWARN và TXPUTE trong DW1000 để các lần phát sau không bị từ chối */
    dwt_write16bitoffsetreg(SYS_STATUS_ID, 3, (uint16_t)SYS_STATUS_TXERR);
    /* Dãn lịch phát sang 10 ms tiếp theo để MCU có đủ thời gian chuẩn bị */
    p->next_raw  = (dwt_readsystimestamphi32() + 10UL * UWB_HI32_PER_MS) & 0xFFFFFFFEUL;
    p->gate_tick = HAL_GetTick();
}

int uwb_periodic_arm(uwb_periodic_t *p, const uint8_t *frame)
{
    int32_t rem = (int32_t)(p->next_raw - dwt_readsystimestamphi32());
    if (rem < (int32_t)UWB_ARM_MIN) {
        g_uwb.tx_fail = 1;
        resync(p);
        return -1;
    }

    dwt_forcetrxoff();
    /* Xóa cờ lỗi cũ trước khi phát */
    dwt_write16bitoffsetreg(SYS_STATUS_ID, 3, (uint16_t)SYS_STATUS_TXERR);

    dwt_writetxdata(UWB_LEN_DATA + 2, (uint8_t *)frame, 0);   /* độ dài gồm 2 byte CRC */
    dwt_writetxfctrl(UWB_LEN_DATA + 2, 0, 0);
    dwt_setdelayedtrxtime(p->next_raw);
    if (dwt_starttx(DWT_START_TX_DELAYED) != DWT_SUCCESS) {
        /* Xóa cờ lỗi vừa phát sinh */
        dwt_write16bitoffsetreg(SYS_STATUS_ID, 3, (uint16_t)SYS_STATUS_TXERR);
        g_uwb.tx_fail = 1;
        resync(p);
        return -2;
    }

    p->armed = 1;
    /* mốc kế tiếp = next_raw cũ + chu kỳ; gate nằm UWB_GATE_MS trước mốc đó (tính theo HAL tick) */
    p->gate_tick = HAL_GetTick() + (uint32_t)rem / UWB_HI32_PER_MS + p->period_ms - UWB_GATE_MS;
    p->next_raw += p->period_hi32;      /* cộng thẳng vào lịch, KHÔNG đọc lại TX timestamp (đã gồm antenna delay) */
    return 0;
}
