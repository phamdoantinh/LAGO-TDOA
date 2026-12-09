#include <stdio.h>
#include <string.h>
#include <stdbool.h>
#include "esp_wifi_types_generic.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/event_groups.h"
#include "freertos/queue.h"
#include "esp_system.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_log.h"
#include "nvs_flash.h"
#include "driver/uart.h"
#include "driver/gpio.h"
#include "lwip/err.h"
#include "lwip/sockets.h"
#include "lwip/sys.h"
#include <lwip/netdb.h>

static const char *TAG = "UWB_BRIDGE";

/* ================= CẤU HÌNH MẠNG & PHẦN CỨNG ================= */
#define WIFI_SSID           "MPEC Local"
#define WIFI_PASS           "mpeclab812"

#define TCP_SERVER_IP       "192.168.2.104"
#define TCP_SERVER_PORT     5000                // Đổi port này khớp với TCP Server trên PC của bạn

#define UART_PORT_NUM       UART_NUM_1          // Dùng UART1 (tránh UART0 dùng để log debug)
#define UART_BAUD_RATE      115200
#define UART_TX_PIN         GPIO_NUM_17         // Chân TX nối với RX của STM32 (nếu cần)
#define UART_RX_PIN         GPIO_NUM_16         // Chân RX nối với TX của STM32
#define UART_RX_BUF_SIZE    4096

/* ================= ĐỊNH NGHĨA GÓI TIN UWB ================= */
#define SYNC_BYTE_1         0x55
#define SYNC_BYTE_2         0xAA
#define HEADER_SIZE         29
#define MAX_CIR_LEN         600
#define MAX_PACKET_SIZE     (HEADER_SIZE + MAX_CIR_LEN + 1) // 630 bytes

// Ép kiểu đóng gói 1-byte alignment chuẩn xác theo cấu trúc STM32
typedef struct __attribute__((packed)) {
    uint8_t  sync[2];       // 0..1: 0x55 0xAA
    uint8_t  type;          // 2: 0 = Heartbeat, 1 = Tag Blink
    uint8_t  anchor;        // 3: ID Anchor (1..8)
    uint32_t hRound;        // 4..7: Số vòng Heartbeat
    uint32_t tRound;        // 8..11: Số vòng Tag
    uint8_t  ts5[5];        // 12..16: Timestamp 40-bit
    float    fpPwr;         // 17..20: First Path Power (dBm)
    float    rxPwr;         // 21..24: RX Power (dBm)
    uint16_t cirLen;        // 25..26: 0 (HB) hoặc 600 (Tag)
    uint16_t fp_idx;        // 27..28: Index mẫu bắt đầu cắt CIR
} uwb_header_t;

// Cấu trúc lưu trữ trong hàng đợi (Queue) để chuyển từ UART sang TCP
typedef struct {
    uint16_t length;
    uint8_t  data[MAX_PACKET_SIZE];
} uwb_packet_item_t;

/* ================= BIẾN TOÀN CỤC ================= */
static EventGroupHandle_t s_wifi_event_group;
#define WIFI_CONNECTED_BIT BIT0

static QueueHandle_t s_packet_queue;

/* ================= XỬ LÝ SỰ KIỆN WI-FI ================= */
static void wifi_event_handler(void* arg, esp_event_base_t event_base,
                                int32_t event_id, void* event_data)
{
    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        xEventGroupClearBits(s_wifi_event_group, WIFI_CONNECTED_BIT);
        ESP_LOGW(TAG, "Mat ket noi Wi-Fi, dang thu ket noi lai...");
        esp_wifi_connect();
    } else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t* event = (ip_event_got_ip_t*) event_data;
        ESP_LOGI(TAG, "Da ket noi Wi-Fi! IP cua ESP32: " IPSTR, IP2STR(&event->ip_info.ip));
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

    esp_event_handler_instance_t instance_any_id;
    esp_event_handler_instance_t instance_got_ip;
    ESP_ERROR_CHECK(esp_event_handler_instance_register(WIFI_EVENT,
                                                        ESP_EVENT_ANY_ID,
                                                        &wifi_event_handler,
                                                        NULL,
                                                        &instance_any_id));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(IP_EVENT,
                                                        IP_EVENT_STA_GOT_IP,
                                                        &wifi_event_handler,
                                                        NULL,
                                                        &instance_got_ip));

    wifi_config_t wifi_config = {
        .sta = {
            .ssid = WIFI_SSID,
            .password = WIFI_PASS,
            // Hỗ trợ cả các router Wi-Fi cũ dùng chuẩn WPA/WPA2-PSK
            .threshold.authmode = WIFI_AUTH_WPA_PSK,
            .sae_pwe_h2e = WPA3_SAE_PWE_BOTH,
        },
    };
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_config));
    ESP_ERROR_CHECK(esp_wifi_start());

    // Tắt chế độ tiết kiệm năng lượng Wi-Fi để giảm độ trễ truyền gói TCP
    esp_wifi_set_ps(WIFI_PS_NONE);
}

/* ================= TASK 1: ĐỌC & BÓC TÁCH GÓI TIN UART ================= */
typedef enum {
    STATE_WAIT_SYNC1,
    STATE_WAIT_SYNC2,
    STATE_READ_HEADER,
    STATE_READ_PAYLOAD_AND_CRC
} parser_state_t;

static void uart_rx_task(void *arg)
{
    const uart_config_t uart_config = {
        .baud_rate = UART_BAUD_RATE,
        .data_bits = UART_DATA_8_BITS,
        .parity    = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };

    ESP_ERROR_CHECK(uart_driver_install(UART_PORT_NUM, UART_RX_BUF_SIZE, 0, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_param_config(UART_PORT_NUM, &uart_config));
    ESP_ERROR_CHECK(uart_set_pin(UART_PORT_NUM, UART_TX_PIN, UART_RX_PIN, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE));

    ESP_LOGI(TAG, "UART da khoi tao (RX Pin: %d, Baud: %d)", UART_RX_PIN, UART_BAUD_RATE);

    uint8_t rx_chunk[256];
    uwb_packet_item_t current_pkt;
    parser_state_t state = STATE_WAIT_SYNC1;
    uint16_t byte_idx = 0;
    uint16_t expected_total_len = 0;

    while (1) {
        int rx_len = uart_read_bytes(UART_PORT_NUM, rx_chunk, sizeof(rx_chunk), pdMS_TO_TICKS(20));
        if (rx_len <= 0) {
            continue;
        }

        for (int i = 0; i < rx_len; i++) {
            uint8_t b = rx_chunk[i];

            switch (state) {
                case STATE_WAIT_SYNC1:
                    if (b == SYNC_BYTE_1) {
                        current_pkt.data[0] = b;
                        state = STATE_WAIT_SYNC2;
                    }
                    break;

                case STATE_WAIT_SYNC2:
                    if (b == SYNC_BYTE_2) {
                        current_pkt.data[1] = b;
                        byte_idx = 2;
                        state = STATE_READ_HEADER;
                    } else if (b == SYNC_BYTE_1) {
                        current_pkt.data[0] = b;
                        state = STATE_WAIT_SYNC2;
                    } else {
                        state = STATE_WAIT_SYNC1;
                    }
                    break;

                case STATE_READ_HEADER:
                    current_pkt.data[byte_idx++] = b;
                    if (byte_idx == HEADER_SIZE) {
                        uwb_header_t *hdr = (uwb_header_t *)current_pkt.data;
                        // Kiểm tra tính hợp lệ của trường cirLen (chỉ nhận 0 hoặc 600) và type (0 hoặc 1)
                        if ((hdr->cirLen == 0 || hdr->cirLen == MAX_CIR_LEN) && (hdr->type <= 1)) {
                            expected_total_len = HEADER_SIZE + hdr->cirLen + 1; // +1 byte CRC
                            state = STATE_READ_PAYLOAD_AND_CRC;
                        } else {
                            ESP_LOGW(TAG, "Header khong hop le (type=%u, cirLen=%u), reset parser", hdr->type, hdr->cirLen);
                            state = STATE_WAIT_SYNC1;
                        }
                    }
                    break;

                case STATE_READ_PAYLOAD_AND_CRC:
                    current_pkt.data[byte_idx++] = b;
                    if (byte_idx == expected_total_len) {
                        // Tính XOR CRC từ byte 0 đến trước byte CRC cuối cùng
                        uint8_t calc_crc = 0;
                        for (uint16_t k = 0; k < expected_total_len - 1; k++) {
                            calc_crc ^= current_pkt.data[k];
                        }
                        uint8_t recv_crc = current_pkt.data[expected_total_len - 1];

                        if (calc_crc == recv_crc) {
                            current_pkt.length = expected_total_len;
                            uwb_header_t *hdr = (uwb_header_t *)current_pkt.data;
                            ESP_LOGD(TAG, "Pkt OK: type=%u, anchor=%u, hRound=%lu, len=%u",
                                     hdr->type, hdr->anchor, (unsigned long)hdr->hRound, current_pkt.length);

                            // Đẩy gói tin vào Queue để gửi qua TCP
                            if (xQueueSend(s_packet_queue, &current_pkt, 0) != pdTRUE) {
                                // Nếu Queue đầy (do mất kết nối TCP lâu), bỏ gói cũ nhất để lưu gói mới nhất
                                uwb_packet_item_t dummy;
                                xQueueReceive(s_packet_queue, &dummy, 0);
                                xQueueSend(s_packet_queue, &current_pkt, 0);
                                ESP_LOGW(TAG, "Queue day, da ghi de goi cu");
                            }
                        } else {
                            ESP_LOGE(TAG, "Loi CRC! Tinh toan: 0x%02X, Nhan duoc: 0x%02X", calc_crc, recv_crc);
                        }
                        state = STATE_WAIT_SYNC1;
                    }
                    break;
            }
        }
    }
}

/* ================= TASK 2: GỬI GÓI TIN QUA TCP CLIENT ================= */
static void tcp_client_task(void *pvParameters)
{
    uwb_packet_item_t pkt;

    while (1) {
        // Đợi cho đến khi Wi-Fi được kết nối
        xEventGroupWaitBits(s_wifi_event_group, WIFI_CONNECTED_BIT, pdFALSE, pdTRUE, portMAX_DELAY);

        struct sockaddr_in dest_addr = { 0 };
        dest_addr.sin_addr.s_addr = inet_addr(TCP_SERVER_IP);
        dest_addr.sin_family = AF_INET;
        dest_addr.sin_port = htons(TCP_SERVER_PORT);

        int sock = socket(AF_INET, SOCK_STREAM, IPPROTO_IP);
        if (sock < 0) {
            ESP_LOGE(TAG, "Khong the tao socket: errno %d", errno);
            vTaskDelay(pdMS_TO_TICKS(2000));
            continue;
        }

        // Bật TCP_NODELAY để gửi ngay lập tức từng frame 200ms mà không bị gom gói (Nagle's algorithm)
        int nodelay = 1;
        setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        ESP_LOGI(TAG, "Dang ket noi TCP toi %s:%d...", TCP_SERVER_IP, TCP_SERVER_PORT);
        int err = connect(sock, (struct sockaddr *)&dest_addr, sizeof(dest_addr));
        if (err != 0) {
            ESP_LOGE(TAG, "Ket noi TCP that bai: errno %d. Thu lai sau 2s...", errno);
            close(sock);
            vTaskDelay(pdMS_TO_TICKS(2000));
            continue;
        }

        ESP_LOGI(TAG, "Da ket noi thanh cong toi TCP Server!");

        // Vòng lặp lấy gói tin từ Queue và gửi qua mạng
        while (1) {
            if (xQueueReceive(s_packet_queue, &pkt, pdMS_TO_TICKS(1000)) == pdTRUE) {
                int to_write = pkt.length;
                int offset = 0;

                while (to_write > 0) {
                    int written = send(sock, pkt.data + offset, to_write, 0);
                    if (written < 0) {
                        ESP_LOGE(TAG, "Loi khi gui TCP: errno %d", errno);
                        break;
                    }
                    to_write -= written;
                    offset += written;
                }

                if (to_write > 0) {
                    // Xảy ra lỗi khi send(), thoát vòng lặp để đóng socket và kết nối lại
                    break;
                }
            } else {
                // Kiểm tra xem Wi-Fi còn kết nối không khi không có dữ liệu UART
                EventBits_t bits = xEventGroupGetBits(s_wifi_event_group);
                if (!(bits & WIFI_CONNECTED_BIT)) {
                    ESP_LOGW(TAG, "Wi-Fi bi ngat, dong socket TCP");
                    break;
                }
            }
        }

        shutdown(sock, 0);
        close(sock);
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}

/* ================= HÀM MAIN ================= */
void app_main(void)
{
    // 1. Khởi tạo bộ nhớ NVS (cần thiết cho Wi-Fi)
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    // 2. Tạo Queue chứa tối đa 15 gói tin (đệm được ~3 giây dữ liệu nếu mạng lag)
    s_packet_queue = xQueueCreate(15, sizeof(uwb_packet_item_t));
    if (s_packet_queue == NULL) {
        ESP_LOGE(TAG, "Khong du RAM de tao Queue!");
        return;
    }

    // 3. Khởi tạo kết nối Wi-Fi
    ESP_LOGI(TAG, "Bat dau khoi tao Wi-Fi STA...");
    wifi_init_sta();

    // 4. Khởi chạy các tiến trình đọc UART và truyền TCP
    xTaskCreatePinnedToCore(uart_rx_task, "uart_rx_task", 4096, NULL, 10, NULL, 1);
    xTaskCreatePinnedToCore(tcp_client_task, "tcp_client_task", 4096, NULL, 5, NULL, 0);
}
