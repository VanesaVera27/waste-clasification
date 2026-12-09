#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>

#include "camera_pins.h"
#include "driver/gpio.h"
#include "driver/sdspi_host.h"
#include "driver/spi_common.h"
#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_now.h"
#include "esp_psram.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "esp_vfs_fat.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "img_converters.h"
#include "nvs_flash.h"
#include "sdmmc_cmd.h"

#include "model_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

static const char *TAG = "TESIS_CAM";

// ===== CONFIGURACIÓN DE PINES =====
#define PIR_GPIO   GPIO_NUM_12
#define FLASH_GPIO GPIO_NUM_4

#define PIN_NUM_MISO GPIO_NUM_2
#define PIN_NUM_MOSI GPIO_NUM_15
#define PIN_NUM_CLK  GPIO_NUM_14
#define PIN_NUM_CS   GPIO_NUM_13

// ===== CONFIGURACIÓN CÁMARA & TFLM =====
#define CONFIG_XCLK_FREQ 8000000
#define CAM_WIDTH        320
#define CAM_HEIGHT       240
#define TARGET_SIZE      128   // Coincide con IMG_SIZE = 128 de Colab
#define NUM_CLASSES      3     // carton, metal, plastico
#define TIE_MARGIN       0.15f // Si la diferencia entre top1 y top2 es menor al 15%, desempata

constexpr int kTensorArenaSize = 1024 * 1024; // 1 MB en PSRAM para 128x128

static const char *const LABELS[NUM_CLASSES] = {
    "carton",
    "metal",
    "plastico"
};

// ===== ESTADO GLOBAL =====
static uint8_t peer_mac_address[] = {0xEC, 0xE3, 0x34, 0xDA, 0xC5, 0xB0};

typedef struct {
    int class_id;
} class_data_t;

static bool esp_now_initialized = false;
static bool sd_mounted = false;
static int photo_count = 0;
static char current_session_dir[32] = "/sdcard";

static uint8_t *tensor_arena = nullptr;
static tflite::MicroInterpreter *interpreter = nullptr;
static TfLiteTensor *input = nullptr;
static uint8_t *rgb_buf = nullptr;

// ===== INICIALIZACIÓN DE PERIFÉRICOS =====

static void init_pir_and_flash() {
    gpio_reset_pin(FLASH_GPIO);
    gpio_set_direction(FLASH_GPIO, GPIO_MODE_OUTPUT);
    gpio_set_level(FLASH_GPIO, 0);

    gpio_reset_pin(PIR_GPIO);
    gpio_set_direction(PIR_GPIO, GPIO_MODE_INPUT);

    vTaskDelay(pdMS_TO_TICKS(500));
}

static esp_err_t init_sdcard() {
    spi_bus_config_t bus_cfg = {};
    bus_cfg.mosi_io_num = PIN_NUM_MOSI;
    bus_cfg.miso_io_num = PIN_NUM_MISO;
    bus_cfg.sclk_io_num = PIN_NUM_CLK;
    bus_cfg.quadwp_io_num = -1;
    bus_cfg.quadhd_io_num = -1;

    esp_err_t ret = spi_bus_initialize(SPI2_HOST, &bus_cfg, SPI_DMA_CH_AUTO);
    if (ret != ESP_OK) return ret;

    sdspi_device_config_t slot_config = SDSPI_DEVICE_CONFIG_DEFAULT();
    slot_config.gpio_cs = PIN_NUM_CS;
    slot_config.host_id = SPI2_HOST;

    esp_vfs_fat_sdmmc_mount_config_t mount_config = {};
    mount_config.format_if_mount_failed = false;
    mount_config.max_files = 5;

    sdmmc_host_t host = SDSPI_HOST_DEFAULT();
    sdmmc_card_t *card = nullptr;
    return esp_vfs_fat_sdspi_mount("/sdcard", &host, &slot_config, &mount_config, &card);
}

static void create_session_folder() {
    int session_id = 0;
    struct stat st;

    do {
        session_id++;
        snprintf(current_session_dir, sizeof(current_session_dir), "/sdcard/s%d", session_id);
    } while (stat(current_session_dir, &st) == 0);

    if (mkdir(current_session_dir, 0775) == 0) {
        ESP_LOGI(TAG, "Nueva sesión creada: %s", current_session_dir);
    } else {
        ESP_LOGE(TAG, "Error al crear carpeta de sesión");
        snprintf(current_session_dir, sizeof(current_session_dir), "/sdcard");
    }
}

static void save_fb_to_sd(camera_fb_t *fb, const char *label) {
    if (!sd_mounted || !fb) return;

    char path[128];
    snprintf(path, sizeof(path), "%s/%d_%.3s.jpg", current_session_dir, photo_count++, label);

    FILE *file = fopen(path, "wb");
    if (!file) {
        ESP_LOGE(TAG, "Error al abrir archivo: %s", path);
        return;
    }

    fwrite(fb->buf, 1, fb->len, file);
    fclose(file);
    ESP_LOGI(TAG, "Foto guardada: %s", path);
}

// ===== ESP-NOW =====

static void init_espnow_master() {
    if (esp_now_init() != ESP_OK) {
        ESP_LOGE(TAG, "Error inicializando ESP-NOW");
        return;
    }

    esp_now_peer_info_t peer_info = {};
    memcpy(peer_info.peer_addr, peer_mac_address, 6);
    peer_info.channel = 0;
    peer_info.encrypt = false;

    if (esp_now_add_peer(&peer_info) != ESP_OK) {
        ESP_LOGE(TAG, "Error al agregar Peer");
        return;
    }

    esp_now_initialized = true;
    ESP_LOGI(TAG, "ESP-NOW Maestro configurado y Peer Esclavo añadido.");
}

static void send_class_by_espnow(int class_index) {
    if (!esp_now_initialized) return;

    class_data_t data = {.class_id = class_index};
    esp_err_t result = esp_now_send(peer_mac_address, reinterpret_cast<uint8_t *>(&data), sizeof(data));

    if (result == ESP_OK) {
        ESP_LOGI(TAG, "ESP-NOW enviado: Clase %d", class_index);
    } else {
        ESP_LOGE(TAG, "Error de envío ESP-NOW: %s", esp_err_to_name(result));
    }
}

// ===== CÁMARA Y MEMORIA =====

static esp_err_t init_camera() {
    camera_config_t config = {};
    config.pin_pwdn = CAM_PIN_PWDN;
    config.pin_reset = CAM_PIN_RESET;
    config.pin_xclk = CAM_PIN_XCLK;
    config.pin_sccb_sda = CAM_PIN_SIOD;
    config.pin_sccb_scl = CAM_PIN_SIOC;
    config.pin_d7 = CAM_PIN_D7;
    config.pin_d6 = CAM_PIN_D6;
    config.pin_d5 = CAM_PIN_D5;
    config.pin_d4 = CAM_PIN_D4;
    config.pin_d3 = CAM_PIN_D3;
    config.pin_d2 = CAM_PIN_D2;
    config.pin_d1 = CAM_PIN_D1;
    config.pin_d0 = CAM_PIN_D0;
    config.pin_vsync = CAM_PIN_VSYNC;
    config.pin_href = CAM_PIN_HREF;
    config.pin_pclk = CAM_PIN_PCLK;

    config.xclk_freq_hz = CONFIG_XCLK_FREQ;
    config.ledc_timer = LEDC_TIMER_0;
    config.ledc_channel = LEDC_CHANNEL_0;
    config.pixel_format = PIXFORMAT_JPEG;
    config.frame_size = FRAMESIZE_QVGA;
    config.jpeg_quality = 12;
    config.fb_count = 1;

    esp_err_t err = esp_camera_init(&config);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Error iniciando cámara: %s", esp_err_to_name(err));
    }
    return err;
}

static bool alloc_buffers() {
    size_t rgb_size = CAM_WIDTH * CAM_HEIGHT * 3;
    if (esp_psram_is_initialized()) {
        rgb_buf = static_cast<uint8_t *>(heap_caps_malloc(rgb_size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
        ESP_LOGI(TAG, "Buffer RGB asignado en PSRAM");
    } else {
        rgb_buf = static_cast<uint8_t *>(malloc(rgb_size));
        ESP_LOGW(TAG, "PSRAM no detectada, buffer RGB en RAM interna");
    }

    if (!rgb_buf) {
        ESP_LOGE(TAG, "No se pudo asignar memoria para rgb_buf");
        return false;
    }
    return true;
}

// ===== TENSORFLOW LITE MICRO =====

static bool init_tflite() {
    ESP_LOGI(TAG, "Inicializando TensorFlow Lite Micro...");

    if (esp_psram_is_initialized()) {
        tensor_arena = static_cast<uint8_t *>(heap_caps_malloc(kTensorArenaSize, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
        ESP_LOGI(TAG, "Usando PSRAM para tensor arena.");
    } else {
        tensor_arena = static_cast<uint8_t *>(malloc(kTensorArenaSize));
        ESP_LOGW(TAG, "PSRAM no detectada, usando RAM interna.");
    }

    if (!tensor_arena) {
        ESP_LOGE(TAG, "No se pudo asignar memoria para tensor_arena");
        return false;
    }

    const tflite::Model *model = tflite::GetModel(modelo_tflite);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "Versión de esquema TFLite incompatible");
        return false;
    }

    static tflite::MicroMutableOpResolver<15> resolver;
    resolver.AddQuantize();
    resolver.AddDequantize();
    resolver.AddConv2D();
    resolver.AddRelu();
    resolver.AddRelu6();
    resolver.AddDepthwiseConv2D();
    resolver.AddAdd();
    resolver.AddMean();
    resolver.AddFullyConnected();
    resolver.AddSoftmax();
    resolver.AddMul();

    static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, kTensorArenaSize);
    interpreter = &static_interpreter;

    if (interpreter->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "Error asignando tensores");
        interpreter = nullptr;
        return false;
    }

    input = interpreter->input(0);
    ESP_LOGI(TAG, "Modelo inicializado. Arena usada: %u bytes",
             static_cast<unsigned>(interpreter->arena_used_bytes()));
    ESP_LOGI(TAG, "Input: %dx%dx%d | type=%d | scale=%.6f | zp=%d",
             input->dims->data[1], input->dims->data[2], input->dims->data[3],
             input->type, input->params.scale, input->params.zero_point);
    return true;
}

// Ejecuta el modelo sobre un frame y llena el arreglo probs[NUM_CLASSES]
static bool infer_frame(camera_fb_t *fb, float probs[NUM_CLASSES]) {
    if (!interpreter || !input || !fb) return false;

    if (!fmt2rgb888(fb->buf, fb->len, fb->format, rgb_buf)) {
        ESP_LOGE(TAG, "Error convirtiendo JPEG a RGB888");
        return false;
    }

    const float scale_y = static_cast<float>(fb->height) / TARGET_SIZE;
    const float scale_x = static_cast<float>(fb->width) / TARGET_SIZE;
    // El modelo ya tiene Rescaling(1./127.5, offset=-1) interno, espera píxeles 0..255
    const float inv_scale = 1.0f / input->params.scale;
    const int zero_point = input->params.zero_point;

    for (int y = 0; y < TARGET_SIZE; y++) {
        int iy = static_cast<int>(y * scale_y);
        for (int x = 0; x < TARGET_SIZE; x++) {
            int ix = static_cast<int>(x * scale_x);
            int src = (iy * fb->width + ix) * 3;
            int dst = (y * TARGET_SIZE + x) * 3;

            for (int c = 0; c < 3; c++) {
                // fmt2rgb888 entrega BGR; invertimos a RGB con (2 - c)
                float pixel_val = static_cast<float>(rgb_buf[src + (2 - c)]);
                int q = static_cast<int>(std::lround(pixel_val * inv_scale)) + zero_point;
                input->data.int8[dst + c] = static_cast<int8_t>(std::clamp(q, -128, 127));
            }
        }
    }

    int64_t t_start = esp_timer_get_time();
    if (interpreter->Invoke() != kTfLiteOk) {
        ESP_LOGE(TAG, "Error ejecutando inferencia");
        return false;
    }
    int64_t elapsed_ms = (esp_timer_get_time() - t_start) / 1000;

    TfLiteTensor *output = interpreter->output(0);
    for (int i = 0; i < NUM_CLASSES; i++) {
        probs[i] = (output->data.int8[i] - output->params.zero_point) * output->params.scale;
        ESP_LOGI(TAG, "  %s: %.2f%%", LABELS[i], probs[i] * 100.0f);
    }
    ESP_LOGI(TAG, "Tiempo inferencia: %lld ms", elapsed_ms);
    return true;
}

// Captura un frame fresco manejando el flash y descartando el buffer viejo
static camera_fb_t *capture_frame_with_flash(int settle_ms) {
    gpio_set_level(FLASH_GPIO, 1);
    vTaskDelay(pdMS_TO_TICKS(settle_ms));

    camera_fb_t *fb_old = esp_camera_fb_get();
    if (fb_old) esp_camera_fb_return(fb_old);

    camera_fb_t *fb = esp_camera_fb_get();
    gpio_set_level(FLASH_GPIO, 0);
    return fb;
}

// Clasifica y, si hay duda entre 2 clases, saca otra foto y desempata solo entre esas 2
static void detect_and_classify() {
    camera_fb_t *fb1 = capture_frame_with_flash(800);
    if (!fb1) {
        ESP_LOGE(TAG, "Fallo al capturar frame inicial");
        return;
    }

    float probs1[NUM_CLASSES] = {0};
    if (!infer_frame(fb1, probs1)) {
        esp_camera_fb_return(fb1);
        return;
    }

    // Buscar las 2 clases con mayor probabilidad
    int top1 = 0, top2 = 1;
    if (probs1[top2] > probs1[top1]) std::swap(top1, top2);

    for (int i = 2; i < NUM_CLASSES; i++) {
        if (probs1[i] > probs1[top1]) {
            top2 = top1;
            top1 = i;
        } else if (probs1[i] > probs1[top2]) {
            top2 = i;
        }
    }

    int winner = top1;
    float final_prob = probs1[top1];
    camera_fb_t *fb_to_save = fb1;

    // Si está peleado entre top1 y top2, desempatamos con una segunda captura
    if ((probs1[top1] - probs1[top2]) < TIE_MARGIN) {
        ESP_LOGW(TAG, "Duda entre %s (%.2f%%) y %s (%.2f%%). Re-evaluando...",
                 LABELS[top1], probs1[top1] * 100.0f,
                 LABELS[top2], probs1[top2] * 100.0f);

        esp_camera_fb_return(fb1); // Liberamos la primera foto antes de pedir otra
        fb_to_save = nullptr;

        camera_fb_t *fb2 = capture_frame_with_flash(500);
        if (fb2) {
            float probs2[NUM_CLASSES] = {0};
            if (infer_frame(fb2, probs2)) {
                float avg1 = (probs1[top1] + probs2[top1]) / 2.0f;
                float avg2 = (probs1[top2] + probs2[top2]) / 2.0f;

                if (avg2 > avg1) {
                    winner = top2;
                    final_prob = avg2;
                } else {
                    winner = top1;
                    final_prob = avg1;
                }
                ESP_LOGI(TAG, "Desempate -> %s: %.2f%% vs %s: %.2f%%",
                         LABELS[top1], avg1 * 100.0f,
                         LABELS[top2], avg2 * 100.0f);
            }
            fb_to_save = fb2;
        }
    }

    const char *label = LABELS[winner];
    ESP_LOGI(TAG, "Objeto final: %s (%.2f%%)", label, final_prob * 100.0f);

    send_class_by_espnow(winner);
    vTaskDelay(pdMS_TO_TICKS(150)); // Respiro para que baje el pico de Wi-Fi antes de escribir en la SD

    if (fb_to_save) {
        save_fb_to_sd(fb_to_save, label);
        esp_camera_fb_return(fb_to_save);
    }
}

// ===== MAIN =====

extern "C" void app_main(void) {
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_start());

    init_espnow_master();
    init_pir_and_flash();

    if (init_sdcard() == ESP_OK) {
        sd_mounted = true;
        create_session_folder();
        photo_count = 0;
    } else {
        ESP_LOGE(TAG, "No se pudo montar la SD; se continuará sin guardar fotos.");
    }

    if (init_camera() != ESP_OK) return;
    if (!alloc_buffers()) return;
    if (!init_tflite()) return;

    ESP_LOGI(TAG, "Sistema listo.");

    while (1) {
        // --- MODO TEMPORAL: Foto automática cada 4 segundos ---
        ESP_LOGI(TAG, "Capturando foto automática...");
        detect_and_classify();
        vTaskDelay(pdMS_TO_TICKS(4000));

        /* --- MODO PIR (descomentar cuando vuelvas a usar el sensor) ---
        if (gpio_get_level(PIR_GPIO) == 1) {
            ESP_LOGI(TAG, "Movimiento detectado");
            detect_and_classify();
            vTaskDelay(pdMS_TO_TICKS(4000));
        }

        vTaskDelay(pdMS_TO_TICKS(100));
        */
    }
}