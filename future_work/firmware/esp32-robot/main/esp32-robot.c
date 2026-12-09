#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <math.h>
#include "esp_wifi_types_generic.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/event_groups.h"
#include "freertos/queue.h"
#include "esp_system.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "nvs_flash.h"
#include "driver/i2c.h"
#include "driver/uart.h"
#include "driver/gpio.h"
#include "lwip/err.h"
#include "lwip/sockets.h"
#include "lwip/sys.h"

static const char *TAG = "DUAL_ENC_FUSION";

/* ================= 1. CẤU HÌNH MẠNG & PHẦN CỨNG ================= */
#define WIFI_SSID               "MPEC Local"
#define WIFI_PASS               "mpeclab812"
#define TCP_SERVER_IP           "192.168.2.104"
#define TCP_SERVER_PORT         8000

// I2C0 cho MPU-9250 / MPU-6500
#define I2C_MASTER_NUM          I2C_NUM_0
#define I2C_MASTER_SDA_IO       GPIO_NUM_21
#define I2C_MASTER_SCL_IO       GPIO_NUM_22
#define I2C_MASTER_FREQ_HZ      400000
#define MPU9250_ADDR            0x68

// UART2 nhận dữ liệu từ mạch UWB ("TX,936,99B917E42B")
#define UWB_UART_NUM            UART_NUM_2
#define UWB_UART_RX_PIN         GPIO_NUM_16
#define UWB_UART_TX_PIN         GPIO_NUM_17
#define UWB_UART_BAUD           115200

// 2 chân ngắt đọc 2 cảm biến quang FC-33 (Bánh Trái & Bánh Phải)
#define ENCODER_LEFT_PIN        GPIO_NUM_4
#define ENCODER_RIGHT_PIN       GPIO_NUM_5
#define ENCODER_DEBOUNCE_US     2000            // Chống nhiễu dội xung 2ms (2000 us) cho mỗi kênh LM393

// Thông số xử lý góc xoay 120 độ từ IMU
#define GYRO_SCALE_2000DPS      16.4f           // LSB/(deg/s) ứng với cấu hình +-2000 dps (0x18)
#define TARGET_TURN_ANGLE       115.0f          // Ngưỡng bắt sự kiện xoay 120 độ (độ)
#define GYRO_DEADZONE_DPS       2.0f            // Ngưỡng lọc nhiễu khi robot đi thẳng / đứng yên
#define YAW_DEADZONE_DPS        0.5f            // Ngưỡng lọc nhiễu khi tích phân góc yaw có dấu (deg/s)

/* ================= 2. CẤU TRÚC GÓI TIN BINARY (34 BYTES) ================= */
#define SYNC_BYTE_1             0x55
#define SYNC_BYTE_2             0xAA

typedef struct __attribute__((packed)) {
    uint8_t  sync[2];           // 0..1: 0x55 0xAA
    uint32_t esp_ts_ms;         // 2..5: Timestamp của ESP32 ngay lúc nhận gói UART2 (ms)
    uint32_t uwb_seq;           // 6..9: Sequence number từ dòng TX (VD: 936)
    uint8_t  uwb_ts5[5];        // 10..14: 5 bytes UWB Timestamp (VD: 99 B9 17 E4 2B)
    int32_t  left_ticks;        // 15..18: Số xung FC-33 Bánh Trái
    int32_t  right_ticks;       // 19..22: Số xung FC-33 Bánh Phải
    float    accum_angle;       // 23..26: Góc xoay tích lũy hiện tại trên IMU (độ)
    uint8_t  turn_120_flag;     // 27: Binary Flag (1 = Vừa xoay 120 độ & reset 2 encoder, 0 = Đi thẳng)
    uint8_t  turn_count;        // 28: Thứ tự đoạn thẳng / số lần đã rẽ 120 độ (Segment ID)
    float    yaw_deg;           // 29..32: Góc yaw CÓ DẤU quanh trục thẳng đứng (độ, CCW nhìn từ trên = dương),
                                //         tích phân liên tục, KHÔNG suy giảm, KHÔNG reset khi rẽ
    uint8_t  crc;               // 33: XOR Checksum từ byte 0 đến byte 32
} sync_packet_t;

_Static_assert(sizeof(sync_packet_t) == 34, "sync_packet_t phai dung 34 bytes (khop PACKET_FORMAT trong fusion_server.py)");

/* ================= 3. BIẾN TOÀN CỤC ĐỒNG BỘ (THREAD-SAFE) ================= */
static portMUX_TYPE s_spinlock = portMUX_INITIALIZER_UNLOCKED;
static volatile int32_t  g_left_ticks       = 0;
static volatile int32_t  g_right_ticks      = 0;
static volatile int64_t  g_last_left_us     = 0;
static volatile int64_t  g_last_right_us    = 0;
static volatile float    g_current_angle    = 0.0f;
static volatile float    g_yaw_deg          = 0.0f;
static volatile uint8_t  g_turn_120_pending = 0;
static volatile uint8_t  g_turn_count       = 0;

static EventGroupHandle_t s_wifi_event_group;
#define WIFI_CONNECTED_BIT BIT0
static QueueHandle_t s_packet_queue;

/* ================= 4. NGẮT PHẦN CỨNG (ISR) CHO 2 WHEEL ENCODER ================= */
static void IRAM_ATTR encoder_left_isr_handler(void* arg)
{
    int64_t now_us = esp_timer_get_time();
    if (now_us - g_last_left_us > ENCODER_DEBOUNCE_US) {
        portENTER_CRITICAL_ISR(&s_spinlock);
        g_left_ticks++;
        portEXIT_CRITICAL_ISR(&s_spinlock);
        g_last_left_us = now_us;
    }
}

static void IRAM_ATTR encoder_right_isr_handler(void* arg)
{
    int64_t now_us = esp_timer_get_time();
    if (now_us - g_last_right_us > ENCODER_DEBOUNCE_US) {
        portENTER_CRITICAL_ISR(&s_spinlock);
        g_right_ticks++;
        portEXIT_CRITICAL_ISR(&s_spinlock);
        g_last_right_us = now_us;
    }
}

static void encoders_init(void)
{
    gpio_config_t io_conf = {
        .intr_type    = GPIO_INTR_POSEDGE,
        .mode         = GPIO_MODE_INPUT,
        .pin_bit_mask = (1ULL << ENCODER_LEFT_PIN) | (1ULL << ENCODER_RIGHT_PIN),
        .pull_up_en   = GPIO_PULLUP_ENABLE,     // Giữ mức cao ổn định ngay cả khi chưa cắm FC-33
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
    };
    ESP_ERROR_CHECK(gpio_config(&io_conf));
    ESP_ERROR_CHECK(gpio_install_isr_service(0));
    ESP_ERROR_CHECK(gpio_isr_handler_add(ENCODER_LEFT_PIN, encoder_left_isr_handler, NULL));
    ESP_ERROR_CHECK(gpio_isr_handler_add(ENCODER_RIGHT_PIN, encoder_right_isr_handler, NULL));
    ESP_LOGI(TAG, "Dual FC-33 Encoders ISR da san sang: Left=GPIO %d, Right=GPIO %d",
             ENCODER_LEFT_PIN, ENCODER_RIGHT_PIN);
}

/* ================= 5. TASK I2C ĐỌC MPU9250 & RESET CẢ 2 ENCODER KHI XOAY 120 ĐỘ ================= */
static esp_err_t i2c_write_byte(uint8_t dev_addr, uint8_t reg_addr, uint8_t data)
{
    uint8_t write_buf[2] = {reg_addr, data};
    return i2c_master_write_to_device(I2C_MASTER_NUM, dev_addr, write_buf, 2, pdMS_TO_TICKS(50));
}

static esp_err_t i2c_read_bytes(uint8_t dev_addr, uint8_t reg_addr, uint8_t *data, size_t len)
{
    return i2c_master_write_read_device(I2C_MASTER_NUM, dev_addr, &reg_addr, 1, data, len, pdMS_TO_TICKS(50));
}

static void imu_task(void *arg)
{
    i2c_config_t conf = {
        .mode             = I2C_MODE_MASTER,
        .sda_io_num       = I2C_MASTER_SDA_IO,
        .scl_io_num       = I2C_MASTER_SCL_IO,
        .sda_pullup_en    = GPIO_PULLUP_ENABLE,
        .scl_pullup_en    = GPIO_PULLUP_ENABLE,
        .master.clk_speed = I2C_MASTER_FREQ_HZ,
    };
    ESP_ERROR_CHECK(i2c_param_config(I2C_MASTER_NUM, &conf));
    ESP_ERROR_CHECK(i2c_driver_install(I2C_MASTER_NUM, conf.mode, 0, 0, 0));
    vTaskDelay(pdMS_TO_TICKS(100));

    // Đánh thức MPU9250, đặt DLPF = 41Hz (0x03), Gyro Full-Scale = +-2000 dps (0x18)
    i2c_write_byte(MPU9250_ADDR, 0x6B, 0x01);
    vTaskDelay(pdMS_TO_TICKS(50));
    i2c_write_byte(MPU9250_ADDR, 0x1A, 0x03);
    i2c_write_byte(MPU9250_ADDR, 0x1B, 0x18);

    // Tự động lấy mẫu Bias Gyro + hướng trọng lực trong 2 giây đầu (200 mẫu)
    ESP_LOGI(TAG, "Giu yen cam bien 2 giay de Calibrate Gyro...");
    float bias_gx = 0.0f, bias_gy = 0.0f, bias_gz = 0.0f;
    float acc_x = 0.0f, acc_y = 0.0f, acc_z = 0.0f;
    int gyro_n = 0, acc_n = 0;
    uint8_t raw[6];
    for (int i = 0; i < 200; i++) {
        if (i2c_read_bytes(MPU9250_ADDR, 0x43, raw, 6) == ESP_OK) {
            bias_gx += (int16_t)((raw[0] << 8) | raw[1]) / GYRO_SCALE_2000DPS;
            bias_gy += (int16_t)((raw[2] << 8) | raw[3]) / GYRO_SCALE_2000DPS;
            bias_gz += (int16_t)((raw[4] << 8) | raw[5]) / GYRO_SCALE_2000DPS;
            gyro_n++;
        }
        // Khi đứng yên, gia tốc kế chỉ đo trọng lực -> cho biết trục thẳng đứng
        if (i2c_read_bytes(MPU9250_ADDR, 0x3B, raw, 6) == ESP_OK) {
            acc_x += (int16_t)((raw[0] << 8) | raw[1]);
            acc_y += (int16_t)((raw[2] << 8) | raw[3]);
            acc_z += (int16_t)((raw[4] << 8) | raw[5]);
            acc_n++;
        }
        vTaskDelay(pdMS_TO_TICKS(10));
    }
    if (gyro_n > 0) {
        bias_gx /= gyro_n;
        bias_gy /= gyro_n;
        bias_gz /= gyro_n;
    }
    ESP_LOGI(TAG, "Calibrate xong! Bias Gyro (dps): X=%.2f, Y=%.2f, Z=%.2f", bias_gx, bias_gy, bias_gz);

    // Vector đơn vị hướng LÊN (ngược trọng lực) trong hệ trục cảm biến.
    // Nhờ vậy yaw luôn là góc xoay quanh trục thẳng đứng dù MPU gắn nằm ngang, dựng đứng hay nghiêng.
    float up_x = 0.0f, up_y = 0.0f, up_z = 1.0f;
    float acc_norm = sqrtf(acc_x * acc_x + acc_y * acc_y + acc_z * acc_z);
    if (acc_n > 0 && acc_norm > 1.0f) {
        up_x = acc_x / acc_norm;
        up_y = acc_y / acc_norm;
        up_z = acc_z / acc_norm;
    } else {
        ESP_LOGW(TAG, "Khong doc duoc gia toc ke -> mac dinh truc Z huong len");
    }
    ESP_LOGI(TAG, "Truc thang dung (he truc cam bien): X=%.2f, Y=%.2f, Z=%.2f", up_x, up_y, up_z);

    float ax_ang = 0.0f, ay_ang = 0.0f, az_ang = 0.0f;
    float yaw_deg = 0.0f;
    bool is_turning_120 = false;
    int64_t prev_us = esp_timer_get_time();
    TickType_t last_wake = xTaskGetTickCount();

    while (1) {
        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(10)); // 100Hz (10ms)

        if (i2c_read_bytes(MPU9250_ADDR, 0x43, raw, 6) != ESP_OK) {
            continue;
        }

        int64_t now_us = esp_timer_get_time();
        float dt = (float)(now_us - prev_us) / 1000000.0f;
        prev_us = now_us;

        float gx = ((int16_t)((raw[0] << 8) | raw[1]) / GYRO_SCALE_2000DPS) - bias_gx;
        float gy = ((int16_t)((raw[2] << 8) | raw[3]) / GYRO_SCALE_2000DPS) - bias_gy;
        float gz = ((int16_t)((raw[4] << 8) | raw[5]) / GYRO_SCALE_2000DPS) - bias_gz;

        // Yaw có dấu = thành phần vận tốc góc quanh trục thẳng đứng (CCW nhìn từ trên = dương).
        // Không suy giảm, không reset khi rẽ -> server dùng độ chênh yaw giữa các gói để
        // kiểm tra số xung encoder có khớp với chuyển động xoay thật của robot hay không.
        float yaw_rate = gx * up_x + gy * up_y + gz * up_z;
        if (fabsf(yaw_rate) >= YAW_DEADZONE_DPS) {
            yaw_deg += yaw_rate * dt;
        }

        float omega_total = sqrtf(gx * gx + gy * gy + gz * gz);

        if (omega_total < GYRO_DEADZONE_DPS) {
            // Robot đang đi thẳng hoặc đứng yên (không xoay)
            if (is_turning_120) {
                // Robot vừa hoàn tất cú xoay 120 độ và dừng xoay -> Chốt reset CẢ 2 Encoder về 0
                portENTER_CRITICAL(&s_spinlock);
                g_left_ticks       = 0;
                g_right_ticks      = 0;
                g_turn_120_pending = 1;
                g_turn_count++;
                portEXIT_CRITICAL(&s_spinlock);

                ESP_LOGW(TAG, ">>> HOAN TAT XOAY 120 DO (Segment #%u) -> Reset Left & Right Encoder = 0 <<<", g_turn_count);
                ax_ang = 0.0f; ay_ang = 0.0f; az_ang = 0.0f;
                is_turning_120 = false;
            } else {
                // Xả dần tích phân sai số trôi khi đang đi thẳng
                ax_ang *= 0.98f;
                ay_ang *= 0.98f;
                az_ang *= 0.98f;
            }
        } else {
            // Robot đang xoay -> Tích phân góc 3D
            ax_ang += gx * dt;
            ay_ang += gy * dt;
            az_ang += gz * dt;
        }

        float total_angle = sqrtf(ax_ang * ax_ang + ay_ang * ay_ang + az_ang * az_ang);

        // Ngay khoảnh khắc vượt mốc 120 độ
        if (total_angle >= TARGET_TURN_ANGLE && !is_turning_120) {
            is_turning_120 = true;
            portENTER_CRITICAL(&s_spinlock);
            g_left_ticks       = 0;
            g_right_ticks      = 0;
            g_turn_120_pending = 1;
            portEXIT_CRITICAL(&s_spinlock);
        }

        portENTER_CRITICAL(&s_spinlock);
        g_current_angle = total_angle;
        g_yaw_deg       = yaw_deg;
        portEXIT_CRITICAL(&s_spinlock);
    }
}

/* ================= 6. TASK UART2: ĐỌC "TX,936,99B917E42B" & CHỐT DỮ LIỆU ================= */
static bool parse_hex_5bytes(const char *hex_str, uint8_t out_bytes[5])
{
    if (strlen(hex_str) < 10) return false;
    for (int i = 0; i < 5; i++) {
        char byte_str[3] = { hex_str[i * 2], hex_str[i * 2 + 1], '\0' };
        out_bytes[i] = (uint8_t)strtoul(byte_str, NULL, 16);
    }
    return true;
}

static void uart2_rx_task(void *arg)
{
    const uart_config_t uart_config = {
        .baud_rate  = UWB_UART_BAUD,
        .data_bits  = UART_DATA_8_BITS,
        .parity     = UART_PARITY_DISABLE,
        .stop_bits  = UART_STOP_BITS_1,
        .flow_ctrl  = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };
    ESP_ERROR_CHECK(uart_driver_install(UWB_UART_NUM, 2048, 0, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_param_config(UWB_UART_NUM, &uart_config));
    ESP_ERROR_CHECK(uart_set_pin(UWB_UART_NUM, UWB_UART_TX_PIN, UWB_UART_RX_PIN, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE));

    ESP_LOGI(TAG, "UART2 RX da khoi tao tren GPIO %d (%d baud)", UWB_UART_RX_PIN, UWB_UART_BAUD);

    char line_buf[64];
    int line_pos = 0;
    uint32_t line_start_ts_ms = 0;
    uint8_t ch;

    while (1) {
        int len = uart_read_bytes(UWB_UART_NUM, &ch, 1, pdMS_TO_TICKS(50));
        if (len <= 0) continue;

        // Lấy timestamp của ESP32 ngay khi bắt được ký tự 'T' đầu dòng
        if (line_pos == 0 && ch == 'T') {
            line_start_ts_ms = (uint32_t)(esp_timer_get_time() / 1000ULL);
        }

        if (ch == '\n' || ch == '\r') {
            if (line_pos > 0) {
                line_buf[line_pos] = '\0';
                line_pos = 0;

                // Kiểm tra đúng cấu trúc "TX,<seq>,<hex10>"
                if (strncmp(line_buf, "TX,", 3) == 0) {
                    char *seq_str = line_buf + 3;
                    char *comma2 = strchr(seq_str, ',');
                    if (comma2 != NULL) {
                        *comma2 = '\0';
                        char *hex_str = comma2 + 1;

                        sync_packet_t pkt = {0};
                        pkt.sync[0]   = SYNC_BYTE_1;
                        pkt.sync[1]   = SYNC_BYTE_2;
                        pkt.esp_ts_ms = line_start_ts_ms;
                        pkt.uwb_seq   = (uint32_t)strtoul(seq_str, NULL, 10);

                        if (parse_hex_5bytes(hex_str, pkt.uwb_ts5)) {
                            // Chốt (Latch) tức thời dữ liệu cả 2 bánh Encoder + IMU
                            portENTER_CRITICAL(&s_spinlock);
                            pkt.left_ticks     = g_left_ticks;
                            pkt.right_ticks    = g_right_ticks;
                            pkt.accum_angle    = g_current_angle;
                            pkt.yaw_deg        = g_yaw_deg;
                            pkt.turn_120_flag  = g_turn_120_pending;
                            pkt.turn_count     = g_turn_count;
                            g_turn_120_pending = 0; // Xóa cờ sau khi đã lấy vào bản tin
                            portEXIT_CRITICAL(&s_spinlock);

                            // Tính XOR CRC
                            uint8_t *raw_b = (uint8_t *)&pkt;
                            uint8_t crc = 0;
                            for (size_t i = 0; i < sizeof(sync_packet_t) - 1; i++) {
                                crc ^= raw_b[i];
                            }
                            pkt.crc = crc;

                            // Đẩy vào Queue gửi qua TCP
                            if (xQueueSend(s_packet_queue, &pkt, 0) != pdTRUE) {
                                sync_packet_t dummy;
                                xQueueReceive(s_packet_queue, &dummy, 0);
                                xQueueSend(s_packet_queue, &pkt, 0);
                            }
                        }
                    }
                }
            }
        } else if (line_pos < (int)sizeof(line_buf) - 1) {
            line_buf[line_pos++] = (char)ch;
        } else {
            line_pos = 0;
        }
    }
}

/* ================= 7. WI-FI & TCP CLIENT TASK (PORT 8000) ================= */
static void wifi_event_handler(void* arg, esp_event_base_t event_base, int32_t event_id, void* event_data)
{
    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        xEventGroupClearBits(s_wifi_event_group, WIFI_CONNECTED_BIT);
        esp_wifi_connect();
    } else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t* event = (ip_event_got_ip_t*) event_data;
        ESP_LOGI(TAG, "Da ket noi Wi-Fi! IP ESP32: " IPSTR, IP2STR(&event->ip_info.ip));
        xEventGroupSetBits(s_wifi_event_group, WIFI_CONNECTED_BIT);
    }
}

static void wifi_init_sta(void)
{
    s_wifi_event_group = xEventGroupCreate();
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL, NULL));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL, NULL));

    wifi_config_t wifi_config = {
        .sta = {
            .ssid = WIFI_SSID,
            .password = WIFI_PASS,
            .threshold.authmode = WIFI_AUTH_WPA_PSK,
            .sae_pwe_h2e = WPA3_SAE_PWE_BOTH,
        },
    };
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_config));
    ESP_ERROR_CHECK(esp_wifi_start());
    esp_wifi_set_ps(WIFI_PS_NONE);
}

static void tcp_client_task(void *pvParameters)
{
    sync_packet_t pkt;
    while (1) {
        xEventGroupWaitBits(s_wifi_event_group, WIFI_CONNECTED_BIT, pdFALSE, pdTRUE, portMAX_DELAY);

        struct sockaddr_in dest_addr = {
            .sin_family = AF_INET,
            .sin_port = htons(TCP_SERVER_PORT),
            .sin_addr.s_addr = inet_addr(TCP_SERVER_IP),
        };

        int sock = socket(AF_INET, SOCK_STREAM, IPPROTO_IP);
        if (sock < 0) {
            vTaskDelay(pdMS_TO_TICKS(2000));
            continue;
        }

        int nodelay = 1;
        setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        ESP_LOGI(TAG, "Dang ket noi TCP toi %s:%d...", TCP_SERVER_IP, TCP_SERVER_PORT);
        if (connect(sock, (struct sockaddr *)&dest_addr, sizeof(dest_addr)) != 0) {
            close(sock);
            vTaskDelay(pdMS_TO_TICKS(2000));
            continue;
        }
        ESP_LOGI(TAG, "Da ket noi TCP Server thanh cong!");

        while (1) {
            if (xQueueReceive(s_packet_queue, &pkt, pdMS_TO_TICKS(1000)) == pdTRUE) {
                int to_write = sizeof(sync_packet_t);
                int offset = 0;
                uint8_t *ptr = (uint8_t *)&pkt;
                while (to_write > 0) {
                    int written = send(sock, ptr + offset, to_write, 0);
                    if (written < 0) break;
                    to_write -= written;
                    offset += written;
                }
                if (to_write > 0) break;
            } else {
                if (!(xEventGroupGetBits(s_wifi_event_group) & WIFI_CONNECTED_BIT)) break;
            }
        }
        shutdown(sock, 0);
        close(sock);
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}

void app_main(void)
{
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    s_packet_queue = xQueueCreate(50, sizeof(sync_packet_t));
    encoders_init();
    wifi_init_sta();

    xTaskCreatePinnedToCore(imu_task, "imu_task", 4096, NULL, 10, NULL, 1);
    xTaskCreatePinnedToCore(uart2_rx_task, "uart2_rx_task", 4096, NULL, 12, NULL, 1);
    xTaskCreatePinnedToCore(tcp_client_task, "tcp_client_task", 4096, NULL, 5, NULL, 0);
}
