/* Port layer + khởi tạo DW1000 + lịch phát delayed TX (STM32F1 HAL, decadriver API 2.7) */
#include "uwb_port.h"
#include "uwb_uart.h"
#include "deca_regs.h"
#include <math.h>
#include <string.h>

extern SPI_HandleTypeDef hspi1;

uwb_evt_t g_uwb;
volatile uint32_t g_uwb_late;
volatile uint32_t g_uwb_reinit;
volatile uint32_t g_uwb_rxreset;
volatile uint32_t g_uwb_foreign;
uint16_t g_cir_start_idx;

/* ---------------- Cấu hình radio (chọn profile trong uwb_config.h) ----------------
 * SFD timeout = preamble + 1 + độ dài SFD - PAC.
 * Độ dài SFD: 6.8M = 8 symbol, 850k nsSFD = 16, 110k nsSFD = 64.
 * PAC theo Bảng 6 User Manual: preamble 128 -> 8, 512 -> 16, 1024 -> 32. */
#if (UWB_PROFILE == UWB_PROFILE_FAST)
static dwt_config_t cfg = {
    2, DWT_PRF_64M, DWT_PLEN_128, DWT_PAC8, 9, 9,
    0,               /* SFD chuẩn */
    DWT_BR_6M8, DWT_PHRMODE_STD,
    (128 + 1 + 8 - 8)
};
#define UWB_FOFS_MULT FREQ_OFFSET_MULTIPLIER
#elif (UWB_PROFILE == UWB_PROFILE_MID)
static dwt_config_t cfg = {
    2, DWT_PRF_64M, DWT_PLEN_512, DWT_PAC16, 9, 9,
    1,               /* SFD riêng của Decawave: nhận ổn định hơn SFD chuẩn ở 850k */
    DWT_BR_850K, DWT_PHRMODE_STD,
    (512 + 1 + 16 - 16)
};
#define UWB_FOFS_MULT FREQ_OFFSET_MULTIPLIER
#elif (UWB_PROFILE == UWB_PROFILE_LONG)
static dwt_config_t cfg = {
    2, DWT_PRF_64M, DWT_PLEN_1024, DWT_PAC32, 9, 9,
    1,               /* SFD riêng của Decawave (64 symbol ở 110k) */
    DWT_BR_110K, DWT_PHRMODE_STD,
    (1024 + 1 + 64 - 32)
};
#define UWB_FOFS_MULT FREQ_OFFSET_MULTIPLIER_110KB
#else
#error "UWB_PROFILE không hợp lệ"
#endif

/* Công suất phát: xem giải thích trong uwb_config.h */
static dwt_txconfig_t txcfg = { UWB_TX_PGDLY, UWB_TXPOWER };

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

/* ---------------- Số ngẫu nhiên (xorshift32), seed từ UID của STM32 + giờ DW1000 ---------------- */
static uint32_t rng_state = 0x6D2B79F5u;

static void rng_seed(void)
{
    const volatile uint32_t *uid = (const volatile uint32_t *)UID_BASE;
    rng_state ^= uid[0] ^ (uid[1] << 7) ^ (uid[2] << 13) ^ dwt_readsystimestamphi32() ^ SysTick->VAL;
    if (rng_state == 0) rng_state = 0x6D2B79F5u;
}

uint32_t uwb_rand(void)
{
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return rng_state = x;
}

/* ---------------- Watchdog độc lập (IWDG), ghi thanh ghi trực tiếp, không cần bật module HAL ---------------- */
static uint8_t wdg_on;

void uwb_wdg_start(void)
{
#if UWB_USE_IWDG
    DBGMCU->CR |= DBGMCU_CR_DBG_IWDG_STOP;     /* dừng watchdog khi CPU đang halt bởi debugger */
    IWDG->KR  = 0xCCCC;                         /* bật watchdog (LSI tự bật) */
    IWDG->KR  = 0x5555;                         /* cho phép ghi PR / RLR */
    IWDG->PR  = 4;                              /* LSI / 64 (~625 Hz với LSI 40 kHz) */
    IWDG->RLR = 1875;                           /* ~3 s (2..4 s vì LSI dao động 30..60 kHz) */
    uint32_t t0 = HAL_GetTick();
    while (IWDG->SR != 0 && (HAL_GetTick() - t0) < 50) { }
    IWDG->KR  = 0xAAAA;
    wdg_on = 1;
#endif
}

void uwb_wdg_kick(void)
{
    if (wdg_on) IWDG->KR = 0xAAAA;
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
    /* không phải frame của hệ thống */
    if (cb->datalength != UWB_LEN_DATA + 2) { g_uwb_foreign++; g_uwb.rx_fail = 1; return; }

    dwt_readrxdata(g_uwb.rx_data, UWB_LEN_DATA, 0);
    if (g_uwb.rx_data[UWB_NET_ID_OFFSET] != UWB_NET_ID) { g_uwb_foreign++; g_uwb.rx_fail = 1; return; }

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

    /* Lệch tần số so với bên phát (ppm). Nếu |giá trị| > ~10 ppm thì crystal của board nên được trim. */
    g_uwb.clk_ppm = (float)dwt_readcarrierintegrator() * (float)(UWB_FOFS_MULT * HERTZ_TO_PPM_MULTIPLIER_CHAN_2);

    g_uwb.rx_ok = 1;
}

static void cb_rxfail(const dwt_cb_data_t *cb) { (void)cb; g_uwb.rx_fail = 1; }

/* ---------------- API ---------------- */
static int init_once(void)
{
    HAL_GPIO_WritePin(DW_NSS_GPIO_Port, DW_NSS_Pin, GPIO_PIN_SET);
    dw_reset();

    spi_rate(SPI_BAUDRATEPRESCALER_4);                 /* <= 3 MHz khi init */
    if (dwt_initialise(DWT_LOADUCODE) == DWT_ERROR) return -1;
    spi_rate(SPI_BAUDRATEPRESCALER_2);
    if (dwt_readdevid() != DWT_DEVICE_ID) {            /* SPI tốc độ cao đọc sai (dây dài, nhiễu) -> giữ tốc độ thấp */
        spi_rate(SPI_BAUDRATEPRESCALER_4);
        if (dwt_readdevid() != DWT_DEVICE_ID) return -1;
    }

    dwt_configure(&cfg);
    dwt_setsmarttxpower(UWB_SMART_TXPOWER);
    dwt_configuretxrf(&txcfg);
    dwt_setrxantennadelay(UWB_ANT_DLY);
    dwt_settxantennadelay(UWB_ANT_DLY);

    dwt_setcallbacks(cb_tx, cb_rxok, cb_rxfail, cb_rxfail);
    dwt_setinterrupt(DWT_INT_TFRS | DWT_INT_RFCG | DWT_INT_RFTO | DWT_INT_RXPTO |
                     DWT_INT_RPHE | DWT_INT_RFCE | DWT_INT_RFSL | DWT_INT_SFDT, 2);
    return 0;
}

int uwb_init(void)
{
    for (uint8_t i = 0; i < UWB_INIT_RETRIES; i++) {
        uwb_wdg_kick();
        if (init_once() == 0) {
            rng_seed();
            return 0;
        }
        HAL_Delay(20);                                 /* DW1000 có thể chưa ổn định nguồn ngay sau khi cấp điện */
    }
    return -1;
}

int uwb_reinit(void)
{
    g_uwb_reinit++;
    g_uwb.tx_done = g_uwb.tx_fail = g_uwb.rx_ok = g_uwb.rx_fail = 0;
    return uwb_init();
}

void uwb_poll(void)
{
    uwb_wdg_kick();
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

void uwb_rx_reset(void)
{
    g_uwb_rxreset++;
    dwt_forcetrxoff();
    dwt_rxreset();
    dwt_rxenable(DWT_START_RX_IMMEDIATE);
}

uint32_t uwb_rx_hi32(void)
{
    return (uint32_t)g_uwb.rx_ts[1] | ((uint32_t)g_uwb.rx_ts[2] << 8) |
           ((uint32_t)g_uwb.rx_ts[3] << 16) | ((uint32_t)g_uwb.rx_ts[4] << 24);
}

void uwb_frame_build(uint8_t *frame, uint8_t type, uint32_t round)
{
    memset(frame, 0, UWB_LEN_DATA);
    frame[0] = type;
    memcpy(frame + 1, &round, 4);
    frame[UWB_NET_ID_OFFSET] = UWB_NET_ID;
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
    p->jitter_hi32 = 0;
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

    /* Khoảng tới lần phát sau = chu kỳ (+ lệch ngẫu nhiên nếu bật), luôn chẵn */
    uint32_t step = p->period_hi32;
    if (p->jitter_hi32) {
        int32_t j = (int32_t)(uwb_rand() % (2u * p->jitter_hi32 + 1u)) - (int32_t)p->jitter_hi32;
        step = (uint32_t)((int32_t)step + j) & 0xFFFFFFFEUL;
    }

    /* mốc kế tiếp = next_raw cũ + step; gate nằm UWB_GATE_MS trước mốc đó (tính theo HAL tick) */
    p->gate_tick = HAL_GetTick() + (uint32_t)rem / UWB_HI32_PER_MS + step / UWB_HI32_PER_MS - UWB_GATE_MS;
    p->next_raw += step;      /* cộng thẳng vào lịch, KHÔNG đọc lại TX timestamp (đã gồm antenna delay) */
    return 0;
}

void uwb_periodic_align(uwb_periodic_t *p, uint32_t ref_hi32, uint32_t grid_hi32, uint32_t offset_hi32)
{
    if (p->armed || grid_hi32 == 0) return;

    int32_t ahead = (int32_t)(p->next_raw - ref_hi32);
    if (ahead < 0) return;                                  /* ref phải nằm trước lần phát kế tiếp */

    int32_t d = (int32_t)offset_hi32 - (int32_t)((uint32_t)ahead % grid_hi32);
    if (d >  (int32_t)(grid_hi32 / 2)) d -= (int32_t)grid_hi32;
    if (d < -(int32_t)(grid_hi32 / 2)) d += (int32_t)grid_hi32;

    uint32_t now  = dwt_readsystimestamphi32();
    uint32_t next = (p->next_raw + (uint32_t)d) & 0xFFFFFFFEUL;
    /* Không dời lần phát vào quá sát hiện tại (cần >= ARM_LEAD + 2 ms để kịp nạp lệnh) */
    for (uint8_t i = 0; i < 8 && (int32_t)(next - now) < (int32_t)(UWB_ARM_LEAD + 2UL * UWB_HI32_PER_MS); i++)
        next += grid_hi32;

    int32_t rem = (int32_t)(next - now);
    if (rem <= 0) return;                                   /* không xảy ra trong thực tế, phòng hờ */

    p->next_raw  = next;
    p->gate_tick = HAL_GetTick() + (uint32_t)rem / UWB_HI32_PER_MS - UWB_GATE_MS;
}
