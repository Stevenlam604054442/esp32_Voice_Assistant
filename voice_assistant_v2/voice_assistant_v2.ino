// ============================================================
// ESP32-S3 AI智能语音助手 —— 设备端 v2（Arduino）
//
// 相对优化版的关键修正（见 review_10.md）：
// 1. 上下行控制帧统一为 JSON（带 id）；上行二进制仍是 PCM，下行播放为裸 Opus（audio_start.codec=opus）
// 2. 处理 busy/error：立刻回空闲并提示，不再干等到超时
// 3. 断线后续传：空闲时若收到 audio_start，仍进入播放（不再丢二进制）
// 4. 播放中按键：先发 cancel，再开始新录音（真正打断）
// 5. 录音块与丢弃缓冲优先放 PSRAM（N16R8 有 8MB）
// 6. WiFi 名、密码、服务器地址由配网写入 NVS，端口固定 8000
// ============================================================
#include <Wire.h>
#include <U8g2lib.h>
#include <Arduino.h>
#include <WiFi.h>
#include <DNSServer.h>
#include <WebServer.h>
#include <Preferences.h>
#include <ESP_I2S.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "freertos/queue.h"
#include "freertos/stream_buffer.h"
#include "esp_heap_caps.h"
#include "esp_system.h"
#include "esp_task_wdt.h"
#include <WebSocketsClient.h>
#include <Update.h>
#include "mbedtls/sha256.h"
#include <atomic>
#include <string.h>
#include <strings.h>
#include <stdlib.h>
// 端口固定 8000。WiFi 名、密码、服务器地址由配网写入 NVS，不再读 secrets.h。
static const uint16_t SERVER_PORT = 8000;
// 当前固件版本。OTA 文件名 firmware_数字.bin 里的数字必须大于这个值才会更新。
// 第一次 USB 烧录本文件后是 1；以后要 OTA，把这里改成更大的数，导出 bin，改名为 firmware_该数字.bin。
static const uint32_t FIRMWARE_VERSION = 3;
// 下行 Opus 解码：Arduino 库管理器安装 pschatzmann/codec-opus（提供 opus.h）
// 不要整套装 audio-tools，只要 codec-opus 即可
#include <opus.h>

struct Ctrl;

// ============================================================
// 参数
// ============================================================
#define OLED_BUF_LEN 2048
#define BUTTON_PIN 46
#define PROV_BUTTON_PIN 15
#define I2S_SCK  4
#define I2S_WS   5
#define I2S_SD   6
#define AUDIO_SAMPLES 2048
// 有 PSRAM 时用更多块，降低上传抖动时的丢块
#define AUDIO_SAMPLES_LENGTH_PSRAM 48
#define AUDIO_SAMPLES_LENGTH_IRAM  12
#define AUDIO_CHUNK_BYTES (AUDIO_SAMPLES * sizeof(int16_t))
#define OLED_SCL 17
#define OLED_SDA 18
#define PLAYER_SD   10
#define PLAYER_DIN  11
#define PLAYER_BCLK 12
#define PLAYER_LRC  13
#define PLAYER_VOLUME 0.1f

// 任务看门狗：业务任务登记后超时未喂狗则复位。Arduino 已初始化 TWDT，后面用 reconfigure。
static const uint32_t TWDT_TIMEOUT_MS = 10000;
// 复位原因单独开 NVS，不和配网 netcfg 混用
static const char* RSTLOG_NS = "rstlog";
static const char* RSTLOG_KEY = "last_rst";

static const uint32_t SAMPLE_RATE_HZ        = 16000;
static const uint32_t DEBOUNCE_MS           = 100;
static const uint32_t BUTTON_POLL_MS        = 10;
static const uint32_t MAX_RECORD_MS         = 30000;
static const uint32_t UPLOAD_TIMEOUT_MS     = 20000;
static const uint32_t REPLY_WAIT_TIMEOUT_MS = 45000; // ASR/AI 先到，TTS 可能更久
static const uint32_t PLAY_TIMEOUT_MS       = 120000;
static const uint32_t PLAY_TAIL_MS          = 500;
static const uint32_t PLAY_HOLD_MS          = 2000;
static const uint32_t SCROLL_STEP_MS        = 40;
static const uint32_t DISPLAY_PERIOD_MS     = 40;
// 有 PSRAM 时播放缓冲 64KB（约 2 秒）；没有时用 48KB（约 1.5 秒），对齐后端 1.5 秒提前量
static const size_t   PLAY_STREAM_BYTES_PSRAM = 65536;
static const size_t   PLAY_STREAM_BYTES_IRAM  = 49152; // 1.5 秒，对齐后端 PLAY_LEAD_SECONDS=1.5，避免开机提前量把播放缓冲挤爆
static const size_t   PLAY_PREBUFFER_BYTES  = 8000;  // 约 0.25 秒，攒够再开播。原来 0.5 秒会推迟出声
static const uint32_t DRAIN_GRACE_MS        = 200;  // 一块采集约 128ms，留一点余量即可

// ============================================================
// 状态与事件
// ============================================================
enum VoiceState { VOICE_IDLE, VOICE_RECORDING, VOICE_PROCESSING, VOICE_PLAYING, VOICE_OTA_CONFIRM, VOICE_OTA_UPDATING };

enum EventType {
    EVT_BTN_DOWN,
    EVT_BTN_UP,
    EVT_WS_DISCONNECTED,
    EVT_WS_CONNECTED,
    EVT_UPLOAD_DONE,
    EVT_UPLOAD_FAILED,
    EVT_PLAY_DRAINED,
    EVT_BUSY,            // 服务端拒收
    EVT_ERROR,           // 服务端报错
    EVT_REPLY_AUDIO_START
};

struct Event {
    EventType type;
    uint32_t session;
};

static std::atomic<VoiceState> voice_state{VOICE_IDLE};
static std::atomic<uint32_t> session_id{0};
static std::atomic<bool> capture_enabled{false};
static std::atomic<bool> upload_stop{false};
static std::atomic<bool> upload_abort{false};
static std::atomic<bool> ws_connected{false};
static std::atomic<bool> reply_started{false};
static std::atomic<bool> reply_end_seen{false};
static std::atomic<bool> reply_play{false};
static std::atomic<bool> reply_drained{false};
static std::atomic<uint32_t> play_flush_req{0};
static std::atomic<uint32_t> discarded_chunks{0};
static std::atomic<bool> upload_sent_audio{false};
static std::atomic<uint32_t> play_dropped_bytes{0};
static std::atomic<bool> expect_resume{false}; // 断线时若在处理/播放，重连后仍可收回答
// 配网键打断后，丢掉这一轮后端续传的回答。下一次开始录音才重新接收。
static std::atomic<bool> discard_reply_until_record{false};
static std::atomic<uint32_t> play_written_bytes{0}; // 本次 audio_start 之后真正写进 I2S 的字节（PCM）
static std::atomic<uint32_t> play_base_bytes{0};    // 续传时服务器已经发过的 PCM 字节

// ---- 局域网 OTA（WebSocket）----
static const uint32_t OTA_CONFIRM_TIMEOUT_MS = 30000;
static const uint32_t OTA_MSG_HOLD_MS = 2000;
static const uint32_t OTA_QUERY_TIMEOUT_MS = 5000;
static const uint32_t OTA_STALL_TIMEOUT_MS = 15000; // 接收固件时超过这么久没有新字节，判传输卡住
static std::atomic<bool> prov_long_press{false};
static std::atomic<bool> ota_info_ready{false};
static std::atomic<bool> ota_available{false};
static std::atomic<bool> ota_begin_ok{false};
static std::atomic<bool> ota_begin_seen{false};
static std::atomic<bool> ota_receiving{false};
static std::atomic<bool> ota_finished{false};   // 成功或失败都置位，voice_task 负责重启
static std::atomic<bool> ota_success{false};
static std::atomic<uint32_t> ota_bytes_done{0};
static std::atomic<uint32_t> ota_bytes_total{0};
static uint32_t ota_remote_version = 0;
static char ota_remote_sha256[65] = {0};
static char ota_fail_reason[40] = {0};
static mbedtls_sha256_context ota_sha_ctx;
static bool ota_sha_inited = false;
static bool ota_update_begun = false;
static uint32_t ota_confirm_at = 0;
static uint32_t ota_last_progress_at = 0;
static uint32_t opus_fail_streak = 0;
static const uint32_t OPUS_FAIL_ABORT = 8; // 连续解码失败太多次，结束本轮播放

// 下行 codec：audio_start 带 "codec":"opus" 时为 true；缺省仍按 PCM，避免旧后端误伤
static bool reply_is_opus = false;
static OpusDecoder* opus_decoder = nullptr;
// 解码输出最多 120ms @ 16kHz 单声道 = 1920 采样
static int16_t opus_pcm_out[1920];
// 串口实测 opus_decoder_get_size(1) = 17776。
// ps_malloc 和 malloc 都失败，说明运行时堆里拿不到这一块。
// 改成编译期静态数组，链接时就占好，不依赖运行时堆。
static const size_t OPUS_DECODER_MEM_BYTES = 20480;
alignas(8) static uint8_t opus_decoder_mem[OPUS_DECODER_MEM_BYTES];
static bool opus_decoder_alloc_failed = false;

// Opus 解码会在栈上用 alloca，常见要 30KB 左右。
// 解码放回 WebSocket 回调，回调跑在 Arduino loop 任务里。
// loop 栈已用 SET_LOOP_TASK_STACK_SIZE 加到 36KB。
// 不再单独建 OpusDecode 任务：那个 40KB 栈 PSRAM 和内部内存都创建失败。
// 也不再为 Opus 包开 96 深的队列，省下大约 39KB，避免把内部内存挤掉导致上传发送失败。

struct SubCue {
    uint32_t pcm;
    uint16_t off;
};
static const int SUB_CUE_MAX = 24;
static SubCue sub_cues[SUB_CUE_MAX];
static int sub_cue_count = 0;

// ============================================================
// 缓冲（PSRAM 优先）
// ============================================================
static uint8_t audio_blocks = AUDIO_SAMPLES_LENGTH_IRAM;
static int16_t* samples_flat = nullptr;          // audio_blocks * AUDIO_SAMPLES
static size_t*  chunk_bytes = nullptr;
static uint32_t* chunk_session = nullptr;
static int16_t* discard_buf = nullptr;
static char     message[OLED_BUF_LEN];
static char     status_hint[64];                 // busy/error 短提示

I2SClass I2S;
I2SClass I2SPlayer;
WebSocketsClient webSocket;
U8G2_SH1106_128X32_VISIONOX_F_HW_I2C u8g2(U8G2_R0, U8X8_PIN_NONE, OLED_SCL, OLED_SDA);

static QueueHandle_t event_q = NULL;
static QueueHandle_t free_q = NULL;
static QueueHandle_t filled_q = NULL;
static QueueHandle_t upload_cmd_q = NULL;
static SemaphoreHandle_t ws_mutex = NULL;
static SemaphoreHandle_t text_mutex = NULL;
static StreamBufferHandle_t play_stream = NULL;
static std::atomic<bool> upload_task_ok{false};
static size_t play_stream_bytes = PLAY_STREAM_BYTES_IRAM;

// Arduino loop 任务默认 8KB 栈。Opus 解码会在栈上临时要大约 30KB。
// 这里直接定义 getArduinoLoopTaskStackSize，不用 SET_LOOP_TASK_STACK_SIZE。
// 那个宏会展开成一个函数。如果放在文件开头的 #include 中间，Arduino 会把
// 后面函数的原型自动插到 enum EventType、struct Ctrl 前面，编译就会报这些类型没声明。
size_t getArduinoLoopTaskStackSize() {
    return 36 * 1024;
}

static inline int16_t* sample_block(uint8_t idx) {
    return samples_flat + ((size_t)idx * AUDIO_SAMPLES);
}

// ============================================================
// JSON 小解析（不引入 ArduinoJson）
// ============================================================
static bool json_find_key(const char* json, const char* key, const char** value_start) {
    // 只认对象键位置，前面应是 { 或 ,（允许空白），避免值里的文本误匹配
    if (!json || !key || !value_start) return false;
    const size_t klen = strlen(key);
    for (const char* p = json; *p; ++p) {
        if (*p != '"') continue;
        if (p > json) {
            const char* b = p - 1;
            while (b > json && (*b == ' ' || *b == '\t' || *b == '\n' || *b == '\r')) b--;
            if (*b != '{' && *b != ',') continue;
        }
        if (strncmp(p + 1, key, klen) != 0 || p[1 + klen] != '"') continue;
        const char* q = p + 1 + klen + 1;
        while (*q == ' ' || *q == '\t') q++;
        if (*q != ':') continue;
        q++;
        while (*q == ' ' || *q == '\t') q++;
        *value_start = q;
        return true;
    }
    return false;
}

static bool json_get_string(const char* json, const char* key, char* out, size_t outlen) {
    const char* p;
    if (!json_find_key(json, key, &p) || *p != '"') return false;
    p++;
    size_t i = 0;
    while (*p && *p != '"' && i + 1 < outlen) {
        if (*p == '\\' && p[1]) { p++; } // 简单跳过转义
        out[i++] = *p++;
    }
    out[i] = '\0';
    return true;
}

static long json_get_long(const char* json, const char* key, long def) {
    const char* p;
    if (!json_find_key(json, key, &p)) return def;
    return strtol(p, nullptr, 10);
}

// ============================================================
// 工具
// ============================================================
static bool event_is_critical(EventType t) {
    return t == EVT_UPLOAD_DONE || t == EVT_UPLOAD_FAILED || t == EVT_BUSY ||
           t == EVT_ERROR || t == EVT_REPLY_AUDIO_START || t == EVT_PLAY_DRAINED ||
           t == EVT_WS_DISCONNECTED || t == EVT_WS_CONNECTED;
}

static void post_event(EventType t) {
    if (!event_q) return;
    Event e{t, session_id.load()};
    // 关键控制事件短等一下，避免队列短暂满时把 busy/error/上传结果丢掉
    TickType_t wait = event_is_critical(t) ? pdMS_TO_TICKS(20) : 0;
    if (xQueueSend(event_q, &e, wait) == pdTRUE) return;
    if (event_is_critical(t)) {
        // 队列满时丢掉一个最旧事件再试一次，尽量保住断线/播放/上传结果
        Event drop;
        if (xQueueReceive(event_q, &drop, 0) == pdTRUE) {
            if (xQueueSend(event_q, &e, 0) == pdTRUE) {
                Serial.printf("事件队列满，丢旧事件 %d 保关键 %d\n", (int)drop.type, (int)t);
                return;
            }
            // 塞不回去就丢新的，并把旧的放回队头
            xQueueSendToFront(event_q, &drop, 0);
        }
    }
    Serial.printf("事件队列满，丢事件 %d\n", (int)t);
}

static void store_message_cstr(const char* s) {
    if (!s) return;
    xSemaphoreTake(text_mutex, portMAX_DELAY);
    strncpy(message, s, OLED_BUF_LEN - 1);
    message[OLED_BUF_LEN - 1] = '\0';
    xSemaphoreGive(text_mutex);
}

static void set_hint(const char* s) {
    strncpy(status_hint, s ? s : "", sizeof(status_hint) - 1);
    status_hint[sizeof(status_hint) - 1] = '\0';
}

static void screen_show(int x, const char* line1, const char* line2) {
    u8g2.clearBuffer();
    u8g2.drawUTF8(0, 12, line1);
    u8g2.drawUTF8(x, 30, line2);
    u8g2.sendBuffer();
}

static void oled_init() {
    u8g2.begin();
    u8g2.enableUTF8Print();
    u8g2.setFont(u8g2_font_wqy12_t_gb2312);
}

static void audio_init() {
    I2S.setPins(I2S_SCK, I2S_WS, -1, I2S_SD);
    if (!I2S.begin(I2S_MODE_STD, SAMPLE_RATE_HZ, I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO)) {
        Serial.println("I2S启动失败");
        while (1) delay(1000);
    }
    Serial.println("I2S启动成功");
}

static void player_init() {
    pinMode(PLAYER_SD, OUTPUT);
    digitalWrite(PLAYER_SD, LOW);
    I2SPlayer.setPins(PLAYER_BCLK, PLAYER_LRC, PLAYER_DIN, -1);
    if (!I2SPlayer.begin(I2S_MODE_STD, SAMPLE_RATE_HZ, I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO)) {
        Serial.println("播放器 I2S 初始化失败！");
        return;
    }
    Serial.println("播放器 I2S 初始化成功！");
}

static inline void player_on()  { digitalWrite(PLAYER_SD, HIGH); }
static inline void player_off() { digitalWrite(PLAYER_SD, LOW); }

// ============================================================
// 复位原因 + 任务看门狗
// ============================================================
static TaskHandle_t th_wifi = NULL;
static TaskHandle_t th_button = NULL;
static TaskHandle_t th_upload = NULL;
static TaskHandle_t th_player = NULL;
static TaskHandle_t th_voice = NULL;
static TaskHandle_t th_audio = NULL;

static const char* reset_reason_str(esp_reset_reason_t r) {
    switch (r) {
        case ESP_RST_UNKNOWN:   return "UNKNOWN";
        case ESP_RST_POWERON:   return "POWERON(上电/掉电后再上电)";
        case ESP_RST_EXT:       return "EXT(外部复位/EN脚)";
        case ESP_RST_SW:        return "SW(软件重启)";
        case ESP_RST_PANIC:     return "PANIC(崩溃)";
        case ESP_RST_INT_WDT:   return "INT_WDT(中断看门狗)";
        case ESP_RST_TASK_WDT:  return "TASK_WDT(任务看门狗)";
        case ESP_RST_WDT:       return "WDT(其它看门狗)";
        case ESP_RST_DEEPSLEEP: return "DEEPSLEEP";
        case ESP_RST_BROWNOUT:  return "BROWNOUT(欠压)";
        case ESP_RST_SDIO:      return "SDIO";
        default:                return "OTHER";
    }
}

static void print_and_save_reset_reason() {
    esp_reset_reason_t now = esp_reset_reason();
    int32_t prev = -1;
    Preferences prefs;
    if (prefs.begin(RSTLOG_NS, true)) {
        // 没有记录时返回 -1；合法 esp_reset_reason_t 都 >= 0
        prev = prefs.getInt(RSTLOG_KEY, -1);
        prefs.end();
    }
    Serial.printf("本次复位原因: %d %s\n", (int)now, reset_reason_str(now));
    if (prev < 0) Serial.println("NVS上次复位原因: (无记录)");
    else Serial.printf("NVS上次复位原因: %d %s\n", (int)prev, reset_reason_str((esp_reset_reason_t)prev));

    if (prefs.begin(RSTLOG_NS, false)) {
        prefs.putInt(RSTLOG_KEY, (int32_t)now);
        prefs.end();
    }
}

static inline void twdt_feed(void) {
    // 任务刚创建、还没登记时喂狗，库会打印 task not found。
    // 先查当前任务是否已登记，没登记就跳过，不调用 reset。
    if (esp_task_wdt_status(NULL) != ESP_OK) return;
    (void)esp_task_wdt_reset();
}

static void twdt_add_one(TaskHandle_t h, const char* name) {
    if (h == NULL) {
        Serial.printf("TWDT跳过(无句柄): %s\n", name);
        return;
    }
    esp_err_t e = esp_task_wdt_add(h);
    Serial.printf("TWDT监视 %s: %s\n", name, esp_err_to_name(e));
}

// 任务都建好之后再改超时、登记业务任务。Arduino 默认已 init，优先 reconfigure。
static void twdt_arm_after_tasks(void) {
    esp_task_wdt_config_t cfg = {};
    cfg.timeout_ms = TWDT_TIMEOUT_MS;
#if defined(portNUM_PROCESSORS)
    cfg.idle_core_mask = (1U << portNUM_PROCESSORS) - 1U;
#else
    cfg.idle_core_mask = 0x3;  // ESP32-S3 双核
#endif
    cfg.trigger_panic = true;

    esp_err_t err = esp_task_wdt_reconfigure(&cfg);
    if (err == ESP_ERR_INVALID_STATE) {
        err = esp_task_wdt_init(&cfg);
    }
    Serial.printf("任务看门狗配置: timeout=%ums cores_mask=0x%lx ret=%s\n",
                  (unsigned)TWDT_TIMEOUT_MS,
                  (unsigned long)cfg.idle_core_mask,
                  esp_err_to_name(err));

    twdt_add_one(th_wifi, "WiFiTask");
    twdt_add_one(th_button, "button_task");
    twdt_add_one(th_upload, "UploadTask");
    twdt_add_one(th_player, "PlayerTask");
    twdt_add_one(th_voice, "voice_task");
    twdt_add_one(th_audio, "AudioTask");
    // setup/loop 跑在 loopTask 上，登记当前任务
    {
        esp_err_t e = esp_task_wdt_add(NULL);
        Serial.printf("TWDT监视 loopTask: %s\n", esp_err_to_name(e));
    }
}

// 配网：NVS 里有记录就用记录连路由器；没有记录才开热点。
// 断线后只重连，不再开热点。
// 配网键 GPIO15：短按进入配网，配网中再短按则放弃并回到原来的网络。
// 长按（按满 2 秒再松开）进入局域网 OTA 确认页。
static const char* PROV_AP_SSID = "Xiaoman-Setup";
static const byte DNS_PORT = 53;
static const uint32_t PROV_LONG_MS = 2000;

static char cfg_ssid[33] = {0};
static char cfg_pass[65] = {0};
static char cfg_host[64] = {0};
static bool prov_saved = false;
static bool prov_routes_ready = false;
static std::atomic<bool> prov_active{false};
static std::atomic<bool> prov_short_press{false};
static std::atomic<bool> prov_button_task_ready{false};
static std::atomic<bool> websocket_started{false};
static std::atomic<bool> websocket_begun{false};

struct ProvButton {
    bool raw_last = false;
    bool stable = false;
    uint32_t changed_at = 0;
    uint32_t down_at = 0;
    bool inited = false;
};
static ProvButton prov_btn;

static void prov_button_poll() {
    if (!prov_btn.inited) {
        pinMode(PROV_BUTTON_PIN, INPUT_PULLDOWN);
        bool r = digitalRead(PROV_BUTTON_PIN) == HIGH;
        prov_btn.raw_last = r;
        prov_btn.stable = r;
        prov_btn.changed_at = millis();
        prov_btn.inited = true;
    }
    bool raw = digitalRead(PROV_BUTTON_PIN) == HIGH;
    uint32_t now = millis();
    if (raw != prov_btn.raw_last) {
        prov_btn.raw_last = raw;
        prov_btn.changed_at = now;
    }
    if (raw != prov_btn.stable && (now - prov_btn.changed_at) >= DEBOUNCE_MS) {
        prov_btn.stable = raw;
        if (prov_btn.stable) {
            prov_btn.down_at = now;
        } else {
            uint32_t held = now - prov_btn.down_at;
            if (held < PROV_LONG_MS) {
                prov_short_press = true;
                Serial.println("配网键短按");
            } else {
                prov_long_press = true;
                Serial.println("配网键长按");
            }
        }
    }
}

static bool take_prov_short_press() {
    return prov_short_press.exchange(false);
}

static bool take_prov_long_press() {
    return prov_long_press.exchange(false);
}

static DNSServer dns_server;
static WebServer prov_server(80);

static void copy_cstr(char* dst, size_t n, const char* src) {
    if (!src) src = "";
    strncpy(dst, src, n - 1);
    dst[n - 1] = '\0';
}

static void normalize_server_host(char* host, size_t n);

static bool load_net_from_nvs() {
    Preferences prefs;
    if (!prefs.begin("netcfg", true)) return false;
    bool has = prefs.isKey("ssid");
    String ssid = prefs.getString("ssid", "");
    String pass = prefs.getString("pass", "");
    String host = prefs.getString("host", "");
    prefs.end();
    if (!has || ssid.length() == 0) return false;
    copy_cstr(cfg_ssid, sizeof(cfg_ssid), ssid.c_str());
    copy_cstr(cfg_pass, sizeof(cfg_pass), pass.c_str());
    copy_cstr(cfg_host, sizeof(cfg_host), host.c_str());
    normalize_server_host(cfg_host, sizeof(cfg_host));
    return true;
}

static void save_net_to_nvs() {
    Preferences prefs;
    prefs.begin("netcfg", false);
    prefs.putString("ssid", cfg_ssid);
    prefs.putString("pass", cfg_pass);
    prefs.putString("host", cfg_host);
    prefs.end();
}


// 配网页里如果写成 ws://IP:8000/ws，库会把整串当主机名，IP 看着对也连不上。
// 只留下主机名或 IPv4，端口固定用 SERVER_PORT。
static void normalize_server_host(char* host, size_t n) {
    if (!host || n == 0) return;
    char* s = host;
    while (*s == ' ' || *s == '\t') s++;
    const char* schemes[] = {"ws://", "wss://", "http://", "https://"};
    for (size_t i = 0; i < 4; i++) {
        size_t len = strlen(schemes[i]);
        if (strncasecmp(s, schemes[i], len) == 0) {
            s += len;
            break;
        }
    }
    char* slash = strchr(s, '/');
    if (slash) *slash = '\0';
    // IPv4 后面的 :8000 去掉。不处理 IPv6。
    char* colon = strrchr(s, ':');
    if (colon && strchr(s, ':') == colon) {
        bool digits = colon[1] != '\0';
        for (char* q = colon + 1; *q; q++) {
            if (*q < '0' || *q > '9') { digits = false; break; }
        }
        if (digits) *colon = '\0';
    }
    size_t len = strlen(s);
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t')) {
        s[--len] = '\0';
    }
    if (s != host) memmove(host, s, len + 1);
}

static String html_escape(const char* s) {
    String out;
    if (!s) return out;
    for (const char* p = s; *p; p++) {
        switch (*p) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            case '\'': out += "&#39;"; break;
            default: out += *p; break;
        }
    }
    return out;
}

static void prov_send_form() {
    String page;
    page.reserve(1800);
    page += F("<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>");
    page += F("<meta name='viewport' content='width=device-width,initial-scale=1'>");
    page += F("<title>小满配网</title></head><body>");
    page += F("<h3>小满配网</h3>");
    page += F("<form method='POST' action='/save'>");
    // 把上次保存的 WiFi 名、密码、服务器地址填进输入框。第一次配网时这三项是空的。
    page += F("<p>WiFi 名称<br><input name='ssid' value='");
    page += html_escape(cfg_ssid);
    page += F("'></p>");
    page += F("<p>WiFi 密码<br><input name='pass' type='password' value='");
    page += html_escape(cfg_pass);
    page += F("'></p>");
    page += F("<p>（没密码的网络，密码留空）</p>");
    page += F("<p>服务器地址<br><input name='host' value='");
    page += html_escape(cfg_host);
    page += F("'></p>");
    page += F("<p><button type='submit'>保存</button></p>");
    page += F("</form></body></html>");
    prov_server.send(200, "text/html; charset=utf-8", page);
}

static void prov_handle_save() {
    String ssid = prov_server.arg("ssid");
    String pass = prov_server.arg("pass");
    String host = prov_server.arg("host");
    ssid.trim();
    host.trim();
    if (ssid.length() == 0) {
        prov_server.send(400, "text/html; charset=utf-8", "<!DOCTYPE html><html lang='zh-CN'><meta charset='utf-8'><body><p>WiFi 名称不能为空</p></body></html>");
        return;
    }
    if (host.length() == 0 && cfg_host[0] == '\0') {
        prov_server.send(400, "text/html; charset=utf-8", "<!DOCTYPE html><html lang='zh-CN'><meta charset='utf-8'><body><p>服务器地址不能为空</p></body></html>");
        return;
    }
    copy_cstr(cfg_ssid, sizeof(cfg_ssid), ssid.c_str());
    copy_cstr(cfg_pass, sizeof(cfg_pass), pass.c_str());  // 留空就存空密码，给没密码的网络
    if (host.length() > 0) copy_cstr(cfg_host, sizeof(cfg_host), host.c_str());
    normalize_server_host(cfg_host, sizeof(cfg_host));
    save_net_to_nvs();
    prov_server.send(200, "text/html; charset=utf-8",
        "<!DOCTYPE html><html lang='zh-CN'><meta charset='utf-8'><body><p>已保存，热点即将关闭。</p></body></html>");
    prov_saved = true;
}

static void prov_redirect_root() {
    prov_server.sendHeader("Location", "http://192.168.4.1/", true);
    prov_server.send(302, "text/plain", "");
}

static void prov_draw_prompt(int scroll_x) {
    u8g2.clearBuffer();
    u8g2.drawUTF8(0, 12, "配网模式");
    u8g2.drawUTF8(scroll_x, 30, "手机连接 Xiaoman-Setup 热点配网");
    u8g2.sendBuffer();
}

static void run_provisioning() {
    prov_saved = false;
    prov_active = true;
    WiFi.mode(WIFI_AP);
    WiFi.softAP(PROV_AP_SSID);
    delay(200);
    IPAddress ap_ip = WiFi.softAPIP();
    dns_server.start(DNS_PORT, "*", ap_ip);

    if (!prov_routes_ready) {
        prov_server.on("/", HTTP_GET, prov_send_form);
        prov_server.on("/save", HTTP_POST, prov_handle_save);
        prov_server.onNotFound(prov_redirect_root);
        prov_routes_ready = true;
    }
    prov_server.begin();

    Serial.print("配网热点: ");
    Serial.println(PROV_AP_SSID);
    Serial.print("配网页: http://");
    Serial.println(ap_ip);

    const char* prompt = "手机连接 Xiaoman-Setup 热点配网";
    int text_w = u8g2.getUTF8Width(prompt);
    int scroll_x = 0;
    uint32_t scroll_at = millis();
    prov_draw_prompt(0);

    while (!prov_saved) {
        twdt_feed();  // 配网可能等人很久，不能因为等人复位
        if (!prov_button_task_ready.load()) prov_button_poll();
        if (take_prov_short_press()) {
            if (cfg_ssid[0] != '\0') {
                Serial.println("配网键：退出配网，不保存");
                break;
            }
            Serial.println("还没有保存过网络，继续配网");
        }
        dns_server.processNextRequest();
        prov_server.handleClient();

        uint32_t now = millis();
        if (text_w > 128 && (now - scroll_at) >= SCROLL_STEP_MS) {
            scroll_at = now;
            scroll_x -= 1;
            if (scroll_x <= -text_w) scroll_x = 128;
            prov_draw_prompt(scroll_x);
        }
        delay(2);
    }
    if (prov_saved) delay(1500);
    prov_server.stop();
    dns_server.stop();
    WiFi.softAPdisconnect(true);
    WiFi.mode(WIFI_STA);
    prov_active = false;
    // 收尾这段延时里按下的配网键不算数，否则一退出又立刻重新进入配网
    prov_short_press = false;
}

static void WIFI_init() {
    if (load_net_from_nvs()) {
        Serial.println("NVS 已有配网记录，直接连路由器");
    } else {
        Serial.println("NVS 没有配网记录，进入配网");
        run_provisioning();
    }
    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);  // 关掉 WiFi 省电休眠，减少收包被推迟造成的播放空档
    WiFi.begin(cfg_ssid, cfg_pass);
    Serial.print("WiFi开始连接: ");
    Serial.println(cfg_ssid);
}

static void WiFiTask(void *pvParameters) {
    bool last = false;
    // 开机 WiFi.begin 之后先让它自己连。任务一启动就 reconnect，会撞上
    // “sta is connecting, return error”。
    uint32_t last_reconnect_at = millis();
    uint32_t backoff_ms = 8000;
    for (;;) {
        twdt_feed();
        wl_status_t st = WiFi.status();
        bool now = (st == WL_CONNECTED);
        if (now != last) {
            if (now) { Serial.print("WiFi连接成功，IP: "); Serial.println(WiFi.localIP()); }
            else       Serial.printf("WiFi断开 status=%d\n", (int)st);
            last = now;
        }
        // 只有明确失败/断开才重连。connecting / idle / scanning 时不要 WiFi.reconnect()。
        bool really_down = (st == WL_DISCONNECTED || st == WL_CONNECTION_LOST ||
                            st == WL_CONNECT_FAILED || st == WL_NO_SSID_AVAIL);
        if (really_down && !prov_active.load()) {
            uint32_t t = millis();
            // 密码错/路由器关机时不要 8 秒狂重连，逐步拉长到 30 秒
            if (t - last_reconnect_at >= backoff_ms) {
                Serial.printf("WiFi 重连（间隔 %u ms）\n", (unsigned)backoff_ms);
                WiFi.disconnect(false);
                if (cfg_ssid[0] != '\0') {
                    WiFi.begin(cfg_ssid, cfg_pass);
                }
                last_reconnect_at = t;
                if (backoff_ms < 30000) backoff_ms += 4000;
            }
        } else if (now) {
            last_reconnect_at = millis();
            backoff_ms = 8000; // 连上后恢复，下次掉线仍从 8 秒起
        }
        vTaskDelay(pdMS_TO_TICKS(3000));
    }
}

// ============================================================
// 局域网 OTA
// ============================================================
static void ota_clear_session_flags() {
    ota_info_ready = false;
    ota_available = false;
    ota_begin_ok = false;
    ota_begin_seen = false;
    ota_receiving = false;
    ota_finished = false;
    ota_success = false;
    ota_bytes_done = 0;
    ota_bytes_total = 0;
    ota_last_progress_at = 0;
    ota_remote_version = 0;
    ota_remote_sha256[0] = '\0';
    ota_fail_reason[0] = '\0';
}

static void ota_sha_reset() {
    if (ota_sha_inited) {
        mbedtls_sha256_free(&ota_sha_ctx);
        ota_sha_inited = false;
    }
    mbedtls_sha256_init(&ota_sha_ctx);
    mbedtls_sha256_starts(&ota_sha_ctx, 0);
    ota_sha_inited = true;
}

static void ota_sha_free() {
    if (ota_sha_inited) {
        mbedtls_sha256_free(&ota_sha_ctx);
        ota_sha_inited = false;
    }
}

static void ota_set_fail(const char* why) {
    if (ota_finished.load()) return;
    strncpy(ota_fail_reason, why ? why : "更新失败", sizeof(ota_fail_reason) - 1);
    ota_fail_reason[sizeof(ota_fail_reason) - 1] = '\0';
    ota_receiving = false;
    ota_success = false;
    if (ota_update_begun) {
        Update.abort();
        ota_update_begun = false;
    }
    ota_sha_free();
    ota_finished = true;
    Serial.printf("OTA失败: %s\n", ota_fail_reason);
}

static bool ota_hex_eq(const char* a, const uint8_t digest[32]) {
    if (!a || strlen(a) != 64) return false;
    for (int i = 0; i < 32; i++) {
        char pair[3] = {a[i * 2], a[i * 2 + 1], 0};
        char* end = nullptr;
        long v = strtol(pair, &end, 16);
        if (end == pair || v < 0 || v > 255) return false;
        if ((uint8_t)v != digest[i]) return false;
    }
    return true;
}

static void ota_handle_bin(const uint8_t* payload, size_t length) {
    if (!ota_receiving.load() || ota_finished.load()) return;
    twdt_feed();
    if (payload == NULL || length == 0) return;

    uint32_t done = ota_bytes_done.load();
    uint32_t total = ota_bytes_total.load();
    if (total == 0) {
        ota_set_fail("固件大小无效");
        return;
    }
    if (done == 0) {
        if (payload[0] != 0xE9) {
            ota_set_fail("不是固件镜像");
            return;
        }
    }
    if (done + (uint32_t)length > total) {
        ota_set_fail("固件长度异常");
        return;
    }

    size_t wrote = Update.write(const_cast<uint8_t*>(payload), length);
    if (wrote != length) {
        ota_set_fail("写入Flash失败");
        return;
    }
    if (ota_sha_inited) {
        mbedtls_sha256_update(&ota_sha_ctx, payload, length);
    }
    ota_bytes_done = done + (uint32_t)length;
    ota_last_progress_at = millis();
    twdt_feed();
}

static void ota_finalize_from_end() {
    if (ota_finished.load()) return;
    twdt_feed();
    uint32_t done = ota_bytes_done.load();
    uint32_t total = ota_bytes_total.load();
    if (done != total) {
        ota_set_fail("接收不完整");
        return;
    }
    uint8_t digest[32];
    if (!ota_sha_inited) {
        ota_set_fail("校验未开始");
        return;
    }
    mbedtls_sha256_finish(&ota_sha_ctx, digest);
    ota_sha_free();
    if (!ota_hex_eq(ota_remote_sha256, digest)) {
        ota_set_fail("校验失败");
        return;
    }
    // end(false)：必须正好写满 begin 时声明的大小
    if (!Update.end(false)) {
        ota_set_fail("镜像无效");
        ota_update_begun = false;
        return;
    }
    ota_update_begun = false;
    ota_receiving = false;
    ota_success = true;
    ota_finished = true;
    Serial.println("OTA校验通过，准备重启切换分区");
}

static void screen_show_ota_progress(uint32_t done, uint32_t total) {
    u8g2.clearBuffer();
    u8g2.drawUTF8(0, 12, "正在更新固件");
    u8g2.drawFrame(0, 18, 128, 10);
    int w = 0;
    if (total > 0) {
        w = (int)(((uint64_t)done * 126ULL) / (uint64_t)total);
        if (w > 126) w = 126;
    }
    if (w > 0) u8g2.drawBox(1, 19, w, 8);
    u8g2.sendBuffer();
}

static void ota_hold_message(const char* line1, const char* line2) {
    uint32_t t0 = millis();
    while ((millis() - t0) < OTA_MSG_HOLD_MS) {
        twdt_feed();
        screen_show(0, line1, line2);
        vTaskDelay(pdMS_TO_TICKS(40));
    }
}

// ============================================================
// WebSocket
// ============================================================
static void push_pcm_to_play_stream(const int16_t* samples, int nsamples) {
    if (samples == NULL || nsamples <= 0) return;
    int16_t tmp[128];
    int i = 0;
    while (i < nsamples) {
        int c = nsamples - i;
        if (c > 128) c = 128;
        for (int k = 0; k < c; k++) {
            tmp[k] = (int16_t)(samples[i + k] * PLAYER_VOLUME);
        }
        size_t sent = xStreamBufferSend(play_stream, tmp, (size_t)c * 2, 0);
        if (sent < (size_t)c * 2) play_dropped_bytes.fetch_add((uint32_t)((size_t)c * 2 - sent));
        i += c;
    }
}

static bool ensure_opus_decoder() {
    if (opus_decoder != nullptr) {
        opus_decoder_ctl(opus_decoder, OPUS_RESET_STATE);
        return true;
    }
    if (opus_decoder_alloc_failed) return false;

    int need = opus_decoder_get_size(1);
    if (need <= 0 || (size_t)need > OPUS_DECODER_MEM_BYTES) {
        opus_decoder_alloc_failed = true;
        Serial.printf("Opus 解码器静态空间不够 need=%d have=%u\n",
                      need, (unsigned)OPUS_DECODER_MEM_BYTES);
        return false;
    }
    opus_decoder = (OpusDecoder*)opus_decoder_mem;
    int err = opus_decoder_init(opus_decoder, (opus_int32)SAMPLE_RATE_HZ, 1);
    if (err != OPUS_OK) {
        opus_decoder_alloc_failed = true;
        Serial.printf("Opus 解码器初始化失败 err=%d\n", err);
        opus_decoder = nullptr;
        return false;
    }
    Serial.printf("Opus 解码器就绪 (%d bytes，静态)\n", need);
    return true;
}

static void push_reply_audio(const uint8_t* payload, size_t length) {
    // v2：只要已收到 audio_start（reply_started），就收；允许从空闲被拉进播放
    VoiceState vst = voice_state.load();
    if (vst == VOICE_OTA_CONFIRM || vst == VOICE_OTA_UPDATING) return;
    if (discard_reply_until_record.load()) return;
    if (payload == NULL || !reply_started.load()) return;

    if (reply_is_opus) {
        // 一个 WebSocket 二进制消息 = 一个裸 Opus 包。
        // 在 loop 回调里解码。loop 栈已经加到 36KB，够 Opus 用。
        if (length == 0) return;
        if (opus_decoder == nullptr && !ensure_opus_decoder()) return;
        int nsamples = opus_decode(
            opus_decoder,
            payload,
            (opus_int32)length,
            opus_pcm_out,
            1920,
            0
        );
        if (nsamples < 0) {
            Serial.printf("Opus 解码失败 %d\n", nsamples);
            opus_fail_streak++;
            if (opus_fail_streak >= OPUS_FAIL_ABORT) {
                set_hint("解码失败");
                post_event(EVT_ERROR);
            }
            return;
        }
        opus_fail_streak = 0;
        push_pcm_to_play_stream(opus_pcm_out, nsamples);
        return;
    }

    // 兼容：没有 codec 字段时仍按 PCM
    size_t n = length / 2;
    const int16_t* samples = (const int16_t*)payload;
    push_pcm_to_play_stream(samples, (int)n);
}

static void handle_ctrl_json(const char* json) {
    char typ[32];
    if (!json_get_string(json, "type", typ, sizeof(typ))) return;

    if (strcmp(typ, "audio_start") == 0) {
        VoiceState vst = voice_state.load();
        if (vst == VOICE_OTA_CONFIRM || vst == VOICE_OTA_UPDATING) {
            Serial.println("OTA中，忽略 audio_start");
            return;
        }
        if (discard_reply_until_record.load()) {
            Serial.println("配网打断后的旧回答，丢弃 audio_start");
            return;
        }
        char codec[16];
        reply_is_opus = false;
        if (json_get_string(json, "codec", codec, sizeof(codec)) && strcmp(codec, "opus") == 0) {
            if (!ensure_opus_decoder()) {
                Serial.println("Opus 解码器不可用，放弃本轮播放");
                set_hint("解码器不可用");
                post_event(EVT_ERROR);
                return;
            }
            reply_is_opus = true;
            Serial.println("准备接收 Opus 音频");
        } else {
            Serial.println("准备接收 PCM 音频");
        }
        // 新一轮下行前清空播放缓冲，避免旧 PCM 和新回答叠在一起
        play_flush_req.fetch_add(1);
        reply_started = true;
        reply_end_seen = false;
        reply_drained = false;
        play_written_bytes = 0;
        play_base_bytes = (uint32_t)json_get_long(json, "pcm_offset", 0);
        opus_fail_streak = 0;
        xSemaphoreTake(text_mutex, portMAX_DELAY);
        sub_cue_count = 0;
        xSemaphoreGive(text_mutex);
        post_event(EVT_REPLY_AUDIO_START);
    } else if (strcmp(typ, "audio_end") == 0) {
        if (discard_reply_until_record.load()) return;
        VoiceState vst = voice_state.load();
        if (vst == VOICE_OTA_CONFIRM || vst == VOICE_OTA_UPDATING) return;
        Serial.println("音频接收完成");
        reply_end_seen = true;
    } else if (strcmp(typ, "sub_cue") == 0) {
        uint32_t pcm = (uint32_t)json_get_long(json, "pcm", 0);
        uint16_t off = (uint16_t)json_get_long(json, "off", 0);
        xSemaphoreTake(text_mutex, portMAX_DELAY);
        int found = -1;
        for (int i = 0; i < sub_cue_count; i++) {
            if (sub_cues[i].pcm == pcm) { found = i; break; }
        }
        if (found >= 0) {
            sub_cues[found].off = off;
        } else if (sub_cue_count < SUB_CUE_MAX) {
            int i = sub_cue_count++;
            while (i > 0 && sub_cues[i - 1].pcm > pcm) {
                sub_cues[i] = sub_cues[i - 1];
                i--;
            }
            sub_cues[i].pcm = pcm;
            sub_cues[i].off = off;
        }
        xSemaphoreGive(text_mutex);
    } else if (strcmp(typ, "asr") == 0 || strcmp(typ, "ai") == 0) {
        char text[OLED_BUF_LEN];
        if (json_get_string(json, "text", text, sizeof(text))) {
            store_message_cstr(text);
        }
    } else if (strcmp(typ, "busy") == 0) {
        char msg[64];
        if (!json_get_string(json, "msg", msg, sizeof(msg))) {
            strncpy(msg, "服务器忙", sizeof(msg) - 1);
            msg[sizeof(msg) - 1] = '\0';
        }
        set_hint(msg);
        post_event(EVT_BUSY);
    } else if (strcmp(typ, "error") == 0) {
        char msg[64];
        if (!json_get_string(json, "msg", msg, sizeof(msg))) {
            strncpy(msg, "服务器错误", sizeof(msg) - 1);
            msg[sizeof(msg) - 1] = '\0';
        }
        set_hint(msg);
        store_message_cstr(msg);
        post_event(EVT_ERROR);
    } else if (strcmp(typ, "ota_info") == 0) {
        // 后端发 1/0；顺带兼容 true/false
        {
            const char* av = nullptr;
            bool avail = (json_get_long(json, "available", 0) != 0);
            if (json_find_key(json, "available", &av) && av) {
                if (strncmp(av, "true", 4) == 0) avail = true;
                else if (strncmp(av, "false", 5) == 0) avail = false;
            }
            ota_available = avail;
        }
        ota_remote_version = (uint32_t)json_get_long(json, "version", 0);
        ota_bytes_total = (uint32_t)json_get_long(json, "size", 0);
        if (!json_get_string(json, "sha256", ota_remote_sha256, sizeof(ota_remote_sha256))) {
            ota_remote_sha256[0] = '\0';
        }
        ota_info_ready = true;
        Serial.printf("ota_info available=%d version=%u size=%u\n",
                      ota_available.load() ? 1 : 0,
                      (unsigned)ota_remote_version,
                      (unsigned)ota_bytes_total.load());
    } else if (strcmp(typ, "ota_begin") == 0) {
        ota_begin_seen = true;
        bool ok = (json_get_long(json, "ok", 0) != 0);
        {
            const char* okp = nullptr;
            if (json_find_key(json, "ok", &okp) && okp) {
                if (strncmp(okp, "true", 4) == 0) ok = true;
                else if (strncmp(okp, "false", 5) == 0) ok = false;
            }
        }
        ota_begin_ok = ok;
        if (!ok) {
            char msg[40];
            if (!json_get_string(json, "msg", msg, sizeof(msg))) {
                strncpy(msg, "服务器拒绝更新", sizeof(msg) - 1);
                msg[sizeof(msg) - 1] = '\0';
            }
            ota_set_fail(msg);
        } else {
            ota_remote_version = (uint32_t)json_get_long(json, "version", (long)ota_remote_version);
            uint32_t sz = (uint32_t)json_get_long(json, "size", (long)ota_bytes_total.load());
            ota_bytes_total = sz;
            char sha[65];
            if (json_get_string(json, "sha256", sha, sizeof(sha)) && sha[0]) {
                strncpy(ota_remote_sha256, sha, sizeof(ota_remote_sha256) - 1);
                ota_remote_sha256[sizeof(ota_remote_sha256) - 1] = '\0';
            }
            if (sz == 0 || ota_remote_sha256[0] == '\0') {
                ota_set_fail("固件信息无效");
            } else if (!Update.begin(sz)) {
                ota_set_fail("无法开始写入");
            } else {
                ota_update_begun = true;
                ota_bytes_done = 0;
                ota_last_progress_at = millis();
                ota_sha_reset();
                ota_receiving = true;
                Serial.printf("OTA开始接收 version=%u size=%u\n",
                              (unsigned)ota_remote_version, (unsigned)sz);
            }
        }
    } else if (strcmp(typ, "ota_end") == 0) {
        if (!ota_receiving.load() && !ota_finished.load()) {
            ota_set_fail("未在更新中");
        } else if (!ota_finished.load()) {
            ota_finalize_from_end();
        }
    } else if (strcmp(typ, "ack") == 0) {
        // 忽略；串口可看
        Serial.printf("ack: %s\n", json);
    }
}

static void websocket_event_handler(WStype_t type, uint8_t * payload, size_t length) {
    switch (type) {
    case WStype_CONNECTED:
        Serial.println("WebSocket连接成功");
        ws_connected = true;
        post_event(EVT_WS_CONNECTED);
        break;
    case WStype_DISCONNECTED:
        Serial.print("WebSocket断开");
        Serial.print(WiFi.status() == WL_CONNECTED ? " WiFi OK" : " WiFi OFF");
        if (payload != NULL && length > 0) {
            Serial.print(" 原因: ");
            Serial.write(payload, length);
        }
        Serial.println();
        ws_connected = false;
        if (ota_receiving.load() && !ota_finished.load()) {
            ota_set_fail("传输中断");
        }
        post_event(EVT_WS_DISCONNECTED);
        break;
    case WStype_ERROR:
        Serial.println("WebSocket发生错误");
        ws_connected = false;
        post_event(EVT_WS_DISCONNECTED);
        break;
    case WStype_TEXT: {
        if (payload == NULL || length == 0) break;
        // 兼容：仍接受旧的纯文本协议，方便对照
        if (length == 11 && memcmp(payload, "audio_start", 11) == 0) {
            if (discard_reply_until_record.load()) {
                Serial.println("配网打断后的旧回答，丢弃 audio_start");
                break;
            }
            reply_is_opus = false; // 旧纯文本协议仍按 PCM
            reply_started = true;
            post_event(EVT_REPLY_AUDIO_START);
            break;
        }
        if (length == 9 && memcmp(payload, "audio_end", 9) == 0) {
            reply_end_seen = true;
            break;
        }
        if (length >= 4 && memcmp(payload, "ASR:", 4) == 0) {
            char tmp[OLED_BUF_LEN];
            size_t n = length - 4;
            if (n > OLED_BUF_LEN - 1) n = OLED_BUF_LEN - 1;
            memcpy(tmp, payload + 4, n);
            tmp[n] = '\0';
            store_message_cstr(tmp);
            break;
        }
        if (length >= 3 && memcmp(payload, "AI:", 3) == 0) {
            char tmp[OLED_BUF_LEN];
            size_t n = length - 3;
            if (n > OLED_BUF_LEN - 1) n = OLED_BUF_LEN - 1;
            memcpy(tmp, payload + 3, n);
            tmp[n] = '\0';
            store_message_cstr(tmp);
            break;
        }
        // JSON：用静态缓冲，避免 WebSocket 回调里 malloc 失败/堆碎片丢控制帧
        static char json_buf[OLED_BUF_LEN + 64];
        if (length >= sizeof(json_buf)) {
            Serial.printf("控制帧过长 %u，截断处理\n", (unsigned)length);
            length = sizeof(json_buf) - 1;
        }
        memcpy(json_buf, payload, length);
        json_buf[length] = '\0';
        handle_ctrl_json(json_buf);
        break;
    }
    case WStype_BIN:
        // 升级中的二进制是固件分块，不能当下行 Opus/PCM 去播
        if (payload == NULL || length == 0) break;
        if (ota_receiving.load()) ota_handle_bin(payload, length);
        else push_reply_audio(payload, length);
        break;
    default:
        break;
    }
}

static void websocket_init() {
    // 只注册回调。WiFi 还没拿到 IP 时不要 begin，否则库会连失败并刷 Header response timeout。
    webSocket.onEvent(websocket_event_handler);
    webSocket.setReconnectInterval(5000);
    websocket_started = true;
    Serial.printf("WebSocket已就绪，等待 WiFi 后连接 %s:%d/ws\n", cfg_host, SERVER_PORT);
}

static void websocket_ensure_begun() {
    if (!websocket_started.load() || ws_mutex == NULL) return;
    if (cfg_host[0] == '\0') return;
    if (websocket_begun.load()) return;
    xSemaphoreTake(ws_mutex, portMAX_DELAY);
    if (!websocket_begun.load()) {
        Serial.printf("WebSocket目标: %s:%d/ws\n", cfg_host, SERVER_PORT);
        webSocket.begin(cfg_host, SERVER_PORT, "/ws");
        websocket_begun = true;
        Serial.println("WebSocket启动");
    }
    xSemaphoreGive(ws_mutex);
}

static void websocket_restart_with_saved_host() {
    if (!websocket_started.load() || ws_mutex == NULL) return;
    xSemaphoreTake(ws_mutex, portMAX_DELAY);
    webSocket.disconnect();
    Serial.printf("WebSocket目标: %s:%d/ws\n", cfg_host, SERVER_PORT);
    webSocket.begin(cfg_host, SERVER_PORT, "/ws");
    websocket_begun = true;
    xSemaphoreGive(ws_mutex);
}

static bool ws_send_txt(const char* s) {
    bool ok = false;
    xSemaphoreTake(ws_mutex, portMAX_DELAY);
    if (ws_connected.load()) ok = webSocket.sendTXT(s, strlen(s));
    xSemaphoreGive(ws_mutex);
    return ok;
}

static bool ws_send_bin(const uint8_t* p, size_t n) {
    bool ok = false;
    bool connected = false;
    xSemaphoreTake(ws_mutex, portMAX_DELAY);
    connected = ws_connected.load();
    if (connected) ok = webSocket.sendBIN(p, n);
    xSemaphoreGive(ws_mutex);
    if (!ok) {
        Serial.printf("二进制发送失败 长度=%u 连接标记=%s 内部空闲=%u 内部最大块=%u\n",
                      (unsigned)n,
                      connected ? "是" : "否",
                      (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                      (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
    }
    return ok;
}

static bool ws_send_ctrl(const char* type, uint32_t id) {
    char buf[96];
    snprintf(buf, sizeof(buf), "{\"type\":\"%s\",\"id\":%u}", type, (unsigned)id);
    return ws_send_txt(buf);
}

// ============================================================
// 按键
// ============================================================
static void task_button(void *pvParameters) {
    pinMode(BUTTON_PIN, INPUT_PULLDOWN);
    prov_button_task_ready = true;
    bool raw_last = digitalRead(BUTTON_PIN);
    bool stable = raw_last;
    uint32_t changed_at = millis();
    for (;;) {
        twdt_feed();
        bool raw = digitalRead(BUTTON_PIN);
        uint32_t now = millis();
        if (raw != raw_last) { raw_last = raw; changed_at = now; }
        if (raw != stable && (now - changed_at) >= DEBOUNCE_MS) {
            stable = raw;
            if (stable == HIGH) { Serial.println("按钮按下"); post_event(EVT_BTN_DOWN); }
            else                { Serial.println("按钮松开"); post_event(EVT_BTN_UP); }
        }
        prov_button_poll();
        vTaskDelay(pdMS_TO_TICKS(BUTTON_POLL_MS));
    }
}

// ============================================================
// 采集
// ============================================================
static void AudioTask(void *pvParameters) {
    bool held = false;
    uint8_t idx = 0;
    uint32_t held_session = 0;

    for (;;) {
        twdt_feed();
        bool rec = capture_enabled.load();
        if (rec && !held) {
            held = (xQueueReceive(free_q, &idx, 0) == pdTRUE);
            if (held) held_session = session_id.load();
        }

        int16_t* dst = held ? sample_block(idx) : discard_buf;
        size_t n = I2S.readBytes((char*)dst, AUDIO_CHUNK_BYTES);
        n &= ~(size_t)1;

        if (held) {
            bool same_session = (held_session == session_id.load());
            if (n > 0 && same_session && !upload_abort.load()) {
                chunk_bytes[idx] = n;
                chunk_session[idx] = held_session;
                if (xQueueSend(filled_q, &idx, 0) != pdTRUE) xQueueSend(free_q, &idx, 0);
            } else {
                xQueueSend(free_q, &idx, 0);
            }
            held = false;
        } else if (rec && n > 0) {
            discarded_chunks.fetch_add(1);
        }
    }
}

// ============================================================
// 上传
// ============================================================
static void UploadTask(void *pvParameters) {
    uint32_t my_session;
    for (;;) {
        twdt_feed();
        // 空闲不能 portMAX_DELAY：否则永远等命令时无法喂狗，会被当成卡死
        if (xQueueReceive(upload_cmd_q, &my_session, pdMS_TO_TICKS(1000)) != pdTRUE) continue;

        bool started = ws_send_ctrl("audio_start", my_session);
        if (!started) {
            Serial.println("WebSocket未连接，本次录音无法上传");
            post_event(EVT_UPLOAD_FAILED);
            uint8_t idx;
            while (xQueueReceive(filled_q, &idx, 0) == pdTRUE) xQueueSend(free_q, &idx, 0);
            continue;
        }

        bool failed = false;
        bool aborted = false;
        bool stop_seen = false;
        uint32_t empty_since = 0;

        for (;;) {
            twdt_feed();
            if (session_id.load() != my_session || upload_abort.load()) { aborted = true; break; }

            uint8_t idx;
            if (xQueueReceive(filled_q, &idx, pdMS_TO_TICKS(50)) == pdTRUE) {
                if (chunk_session[idx] != my_session) {
                    xQueueSend(free_q, &idx, 0);
                    continue;
                }
                bool ok = ws_send_bin((const uint8_t*)sample_block(idx), chunk_bytes[idx]);
                xQueueSend(free_q, &idx, 0);
                if (!ok) { Serial.println("WebSocket音频发送失败"); failed = true; break; }
                upload_sent_audio = true;
                stop_seen = false;
                continue;
            }

            if (upload_stop.load() && session_id.load() == my_session) {
                uint32_t now = millis();
                if (!stop_seen) { stop_seen = true; empty_since = now; }
                else if (now - empty_since >= DRAIN_GRACE_MS) break;
            }
        }

        if (aborted) {
            uint8_t idx;
            while (xQueueReceive(filled_q, &idx, 0) == pdTRUE) xQueueSend(free_q, &idx, 0);
            // 被打断/取消时不要补 audio_end，否则服务器可能把半截录音拿去识别
            if (session_id.load() == my_session) ws_send_ctrl("cancel", my_session);
            continue;
        }

        if (failed) {
            uint8_t idx;
            while (xQueueReceive(filled_q, &idx, 0) == pdTRUE) xQueueSend(free_q, &idx, 0);
            // 上传中途失败同样发 cancel，避免服务器按 audio_end 处理残缺音频，再把回答推回空闲设备
            if (session_id.load() == my_session) ws_send_ctrl("cancel", my_session);
            post_event(EVT_UPLOAD_FAILED);
            continue;
        }

        Serial.println("音频已全部上传");
        // 这一轮如果已经被新的录音顶掉，不要再补发 audio_end。
        // 否则服务端可能刚开始收新录音、缓冲还是空的，就回「没有收到音频」。
        if (session_id.load() == my_session) ws_send_ctrl("audio_end", my_session);
        else Serial.println("旧会话上传结束，不补发 audio_end");
        post_event(EVT_UPLOAD_DONE);
    }
}

// ============================================================
// 播放
// ============================================================
static void PlayerTask(void *pvParameters) {
    uint8_t buf[1024];
    size_t pending = 0;
    size_t pending_off = 0;
    uint32_t flush_seen = play_flush_req.load();
    bool tail_timing = false;
    uint32_t tail_start = 0;
    bool primed = false;  // 预缓冲够了才开始往 I2S 写

    for (;;) {
        twdt_feed();
        uint32_t f = play_flush_req.load();
        if (f != flush_seen) {
            flush_seen = f;
            pending = 0;
            pending_off = 0;
            primed = false;
            // 大缓冲清空时也喂狗，避免极端情况下连清多次触发看门狗
            while (xStreamBufferReceive(play_stream, buf, sizeof(buf), 0) > 0) {
                twdt_feed();
            }
            tail_timing = false;
        }

        if (!reply_play.load()) {
            primed = false;
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }

        if (!primed) {
            size_t avail = xStreamBufferBytesAvailable(play_stream) + (pending - pending_off);
            if (avail < PLAY_PREBUFFER_BYTES && !reply_end_seen.load()) {
                vTaskDelay(pdMS_TO_TICKS(10));
                continue;
            }
            primed = true;
        }

        if (pending_off >= pending) {
            pending = xStreamBufferReceive(play_stream, buf, sizeof(buf), pdMS_TO_TICKS(20));
            pending &= ~(size_t)1;
            pending_off = 0;
        }

        if (pending > pending_off) {
            size_t w = I2SPlayer.write(buf + pending_off, pending - pending_off);
            if (w == 0) {
                vTaskDelay(pdMS_TO_TICKS(1));  // I2S 这次没吃下，留着下次写，不丢
            } else {
                pending_off += w;
                play_written_bytes.fetch_add((uint32_t)w);
            }
            tail_timing = false;
            continue;
        }

        if (reply_end_seen.load() && !reply_drained.load()) {
            uint32_t now = millis();
            if (!tail_timing) { tail_timing = true; tail_start = now; }
            else if (now - tail_start >= PLAY_TAIL_MS) {
                player_off();
                reply_play = false;
                reply_drained = true;
                post_event(EVT_PLAY_DRAINED);
            }
        }
    }
}

// ============================================================
// 控制任务
// ============================================================
struct Ctrl {
    uint32_t record_start = 0;
    uint32_t proc_start = 0;
    uint32_t upload_done_at = 0;
    bool     upload_done = false;
    uint32_t play_start = 0;
    uint32_t hold_start = 0;
    bool     holding = false;
    bool     both_done = false;
    uint32_t both_done_at = 0;
    int      scroll_x = 0;
    uint32_t scroll_last = 0;
    bool     scroll_done = false;
    bool     btn_held = false;
    bool     pending_down = false;
    bool     pending_up = false;
};

static void start_recording(Ctrl& c) {
    session_id++;
    discard_reply_until_record = false;
    upload_abort = false;
    upload_stop = false;
    reply_started = false;
    reply_end_seen = false;
    reply_drained = false;
    reply_play = false;
    expect_resume = false;
    play_flush_req.fetch_add(1);
    discarded_chunks = 0;
    play_dropped_bytes = 0;
    set_hint("");
    store_message_cstr("");

    uint32_t s = session_id.load();
    upload_sent_audio = false;
    if (!upload_task_ok.load()) {
        Serial.println("UploadTask 未创建，无法录音上传");
        set_hint("上传任务失败");
        voice_state = VOICE_IDLE;
        post_event(EVT_UPLOAD_FAILED);
        return;
    }
    // 上传任务可能还在收尾旧会话，短等而不是 timeout=0 直接丢掉命令
    if (xQueueSend(upload_cmd_q, &s, pdMS_TO_TICKS(100)) != pdTRUE) {
        Serial.println("上传命令队列满，本轮录音取消");
        set_hint("上传繁忙");
        voice_state = VOICE_IDLE;
        post_event(EVT_UPLOAD_FAILED);
        return;
    }
    capture_enabled = true;
    c.record_start = millis();
    c.pending_down = c.pending_up = false;
    voice_state = VOICE_RECORDING;
    Serial.printf("进入录音状态（会话 %u）\n", (unsigned)s);
}

static void stop_recording(Ctrl& c) {
    capture_enabled = false;
    upload_stop = true;
    c.proc_start = millis();
    c.upload_done = false;
    voice_state = VOICE_PROCESSING;
    Serial.println("录音结束，服务器处理中...");
}

static void enter_playing(Ctrl& c) {
    if (discard_reply_until_record.load()) {
        reply_started = false;
        reply_play = false;
        player_off();
        Serial.println("配网打断后的旧回答，不进入播放");
        return;
    }
    player_on();
    reply_play = true;
    expect_resume = false;
    uint32_t now = millis();
    c.play_start = now;
    c.scroll_x = 0;
    c.scroll_last = now;
    c.scroll_done = false;
    c.holding = false;
    c.both_done = false;
    voice_state = VOICE_PLAYING;
    Serial.println("正在播放...");
}

static void back_to_idle(Ctrl& c, const char* why) {
    capture_enabled = false;
    upload_abort = true;
    upload_stop = false;
    reply_started = false;
    reply_end_seen = false;
    reply_drained = false;
    reply_is_opus = false;
    reply_play = false;
    expect_resume = false;
    opus_fail_streak = 0;
    play_flush_req.fetch_add(1);
    player_off();
    voice_state = VOICE_IDLE;
    Serial.printf("回到空闲状态（%s）丢块=%u 播放丢字节=%u\n", why ? why : "",
                  (unsigned)discarded_chunks.load(), (unsigned)play_dropped_bytes.load());
    // 回到空闲就停在空闲。按键还按着也不自动再录音，等下一次按下事件。
    c.pending_down = c.pending_up = false;
    c.btn_held = false;
}

// 进入 OTA 确认页：停掉当前录音/处理/播放，保持 STA 和 WebSocket，不开配网热点。
static void enter_ota_confirm(Ctrl& c) {
    discard_reply_until_record = true;
    uint32_t old_sid = session_id.load();
    session_id.fetch_add(1);
    ws_send_ctrl("cancel", old_sid);
    capture_enabled = false;
    upload_abort = true;
    reply_started = false;
    reply_end_seen = false;
    reply_drained = false;
    reply_is_opus = false;
    reply_play = false;
    expect_resume = false;
    play_flush_req.fetch_add(1);
    player_off();
    ota_clear_session_flags();
    c.pending_down = c.pending_up = false;
    // 清掉队列里旧的录音键事件，避免确认页把残留 EVT_BTN_DOWN 当成「是」
    if (event_q) {
        Event drop;
        while (xQueueReceive(event_q, &drop, 0) == pdTRUE) {}
    }
    take_prov_short_press();
    take_prov_long_press();
    ota_confirm_at = millis();
    voice_state = VOICE_OTA_CONFIRM;
    Serial.println("进入OTA确认页");
}

static void ota_wait_and_restart_on_fail(Ctrl& c) {
    const char* why = ota_fail_reason[0] ? ota_fail_reason : "更新失败";
    ota_hold_message("更新失败", why);
    Serial.printf("OTA失败后重启（仍运行旧固件）: %s\n", why);
    // 不切换启动分区；abort 后重启还是旧程序
    delay(50);
    ESP.restart();
}

static bool ota_run_query_and_begin(Ctrl& c) {
    if (!ws_connected.load()) {
        ota_hold_message("未连接服务器", "");
        back_to_idle(c, "OTA未连接服务器");
        return false;
    }

    ota_clear_session_flags();
    char qbuf[64];
    snprintf(qbuf, sizeof(qbuf), "{\"type\":\"ota_query\",\"version\":%u}", (unsigned)FIRMWARE_VERSION);
    if (!ws_send_txt(qbuf)) {
        ota_hold_message("未连接服务器", "");
        back_to_idle(c, "OTA查询发送失败");
        return false;
    }

    uint32_t t0 = millis();
    while (!ota_info_ready.load()) {
        twdt_feed();
        if (!ws_connected.load()) {
            ota_hold_message("未连接服务器", "");
            back_to_idle(c, "OTA查询时断开");
            return false;
        }
        if ((millis() - t0) >= OTA_QUERY_TIMEOUT_MS) {
            ota_hold_message("没有可更新固件", "查询超时");
            back_to_idle(c, "OTA查询超时");
            return false;
        }
        vTaskDelay(pdMS_TO_TICKS(20));
    }

    if (!ota_available.load() || ota_remote_version <= FIRMWARE_VERSION || ota_bytes_total.load() == 0) {
        ota_hold_message("没有可更新固件", "");
        back_to_idle(c, "没有可更新固件");
        return false;
    }

    voice_state = VOICE_OTA_UPDATING;
    screen_show_ota_progress(0, ota_bytes_total.load());

    char bbuf[80];
    snprintf(bbuf, sizeof(bbuf),
             "{\"type\":\"ota_begin\",\"version\":%u}",
             (unsigned)ota_remote_version);
    if (!ws_send_txt(bbuf)) {
        ota_set_fail("请求更新失败");
        ota_wait_and_restart_on_fail(c);
        return false;
    }

    t0 = millis();
    while (!ota_begin_seen.load() && !ota_finished.load()) {
        twdt_feed();
        if (!ws_connected.load()) {
            ota_set_fail("传输中断");
            break;
        }
        if ((millis() - t0) >= OTA_QUERY_TIMEOUT_MS) {
            ota_set_fail("开始更新超时");
            break;
        }
        vTaskDelay(pdMS_TO_TICKS(20));
    }

    if (ota_finished.load() && !ota_success.load()) {
        ota_wait_and_restart_on_fail(c);
        return false;
    }
    if (!ota_receiving.load() && !ota_finished.load()) {
        ota_set_fail("未能开始更新");
        ota_wait_and_restart_on_fail(c);
        return false;
    }
    return true;
}

static void barge_in_to_record(Ctrl& c) {
    // 播放中打断：通知服务器取消，再开新录音
    ws_send_ctrl("cancel", session_id.load());
    capture_enabled = false;
    upload_abort = true;
    reply_started = false;
    reply_end_seen = false;
    reply_drained = false;
    reply_is_opus = false;
    reply_play = false;
    expect_resume = false;
    play_flush_req.fetch_add(1);
    player_off();
    start_recording(c);
}

static size_t utf8_char_len(unsigned char c) {
    if ((c & 0x80) == 0) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

static int prefix_width_bytes(const char* s, size_t byte_off) {
    static char prefix[OLED_BUF_LEN];
    size_t n = strlen(s);
    if (byte_off > n) byte_off = n;
    // 不要切在一个汉字中间
    while (byte_off > 0 && ((unsigned char)s[byte_off] & 0xC0) == 0x80) byte_off--;
    memcpy(prefix, s, byte_off);
    prefix[byte_off] = '\0';
    return u8g2.getUTF8Width(prefix);
}

// 按已经播出去的音频，算出字幕滚动位置。
// 播放点在字里面也按比例走，再把这个点放到屏幕正中间，避免一字一跳。
static int subtitle_scroll_x() {
    uint32_t played = play_base_bytes.load() + play_written_bytes.load();
    xSemaphoreTake(text_mutex, portMAX_DELAY);
    size_t text_len = strlen(message);

    // pos = pos_num / denom，单位是字幕的 utf-8 字节。保留分子，字内才不会按字节截断。
    uint64_t denom = 1;
    uint64_t pos_num = 0;
    if (sub_cue_count > 0) {
        int i = 0;
        while (i + 1 < sub_cue_count && sub_cues[i + 1].pcm <= played) i++;
        uint32_t pcm0 = sub_cues[i].pcm;
        uint32_t off0 = sub_cues[i].off;
        if (i + 1 < sub_cue_count && sub_cues[i + 1].pcm > pcm0) {
            uint32_t pcm1 = sub_cues[i + 1].pcm;
            uint32_t off1 = sub_cues[i + 1].off;
            uint32_t span = pcm1 - pcm0;
            uint32_t dt = played > pcm0 ? played - pcm0 : 0;
            if (dt > span) dt = span;
            denom = span;
            pos_num = (uint64_t)off0 * span + (uint64_t)(off1 - off0) * dt;
        } else if (pcm0 > 0 && played < pcm0 && (sub_cue_count == 1 || i == 0)) {
            // 只有一个句尾标记、还没有下一句时，按这一句内部匀速往句尾走
            denom = pcm0;
            pos_num = (uint64_t)off0 * played;
        } else {
            pos_num = off0;
        }
    }
    if (denom == 0) denom = 1;
    uint64_t end_num = (uint64_t)text_len * denom;
    if (pos_num > end_num) pos_num = end_num;

    if (text_len == 0) {
        xSemaphoreGive(text_mutex);
        return 64;
    }

    size_t loc = (size_t)(pos_num / denom);
    size_t char_start = loc;
    if (char_start >= text_len) {
        char_start = text_len - 1;
    }
    while (char_start > 0 && ((unsigned char)message[char_start] & 0xC0) == 0x80) char_start--;

    size_t clen = utf8_char_len((unsigned char)message[char_start]);
    if (char_start + clen > text_len) clen = text_len - char_start;

    int before = prefix_width_bytes(message, char_start);
    int glyph = 0;
    if (clen > 0) {
        glyph = prefix_width_bytes(message, char_start + clen) - before;
    }

    // 字内比例：0 是这个字的左边缘，一半是中心，1 是右边缘。
    uint64_t start_num = (uint64_t)char_start * denom;
    uint64_t inside_num = pos_num > start_num ? pos_num - start_num : 0;
    uint64_t char_den = (uint64_t)clen * denom;
    int inside_px = 0;
    if (char_den > 0 && glyph > 0) {
        if (inside_num > char_den) inside_num = char_den;
        inside_px = (int)((uint64_t)glyph * inside_num / char_den);
    }
    xSemaphoreGive(text_mutex);
    return 64 - before - inside_px;
}

static void task_voice(void *pvParameters) {
    Ctrl c;
    static char line1[32];
    static char line2[OLED_BUF_LEN];
    static char last_l1[32];
    static char last_l2[OLED_BUF_LEN];
    int last_x = 1;
    bool drawn = false;

    for (;;) {
        twdt_feed();
        Event e;
        bool got = (xQueueReceive(event_q, &e, pdMS_TO_TICKS(DISPLAY_PERIOD_MS)) == pdTRUE);

        VoiceState st0 = voice_state.load();

        // OTA 更新中：两个键都失效，只刷进度；结束则重启。
        if (st0 == VOICE_OTA_UPDATING) {
            // 确认页残留的配网键事件丢掉，避免更新结束后误进配网
            take_prov_short_press();
            take_prov_long_press();
            // 更新途中忽略按键事件。断线失败只在 WebSocket 回调里 ota_set_fail，
            // 避免和 loop 里写 Flash/算哈希抢同一份 mbedtls 上下文。
            (void)got;
            if (ota_receiving.load() && !ota_finished.load()) {
                uint32_t last = ota_last_progress_at;
                if (last != 0 && (millis() - last) >= OTA_STALL_TIMEOUT_MS) {
                    ota_set_fail("传输超时");
                }
            }
            if (ota_finished.load()) {
                if (ota_success.load()) {
                    Serial.println("OTA成功，重启切换到新固件");
                    screen_show(0, "更新成功", "正在重启");
                    delay(300);
                    ESP.restart();
                }
                ota_wait_and_restart_on_fail(c);
            }
            screen_show_ota_progress(ota_bytes_done.load(), ota_bytes_total.load());
            drawn = false;
            continue;
        }

        // OTA 确认页：GPIO15=否，GPIO46=是；30 秒无操作回空闲。
        if (st0 == VOICE_OTA_CONFIRM) {
            take_prov_long_press();  // 确认页长按也当取消
            if (take_prov_short_press()) {
                take_prov_long_press();
                back_to_idle(c, "取消OTA");
                drawn = false;
                continue;
            }
            uint32_t now_c = millis();
            if ((now_c - ota_confirm_at) >= OTA_CONFIRM_TIMEOUT_MS) {
                take_prov_short_press();
                take_prov_long_press();
                back_to_idle(c, "OTA确认超时");
                drawn = false;
                continue;
            }
            if (got && e.type == EVT_BTN_DOWN) {
                // 是：查询并开始更新
                if (!ota_run_query_and_begin(c)) {
                    drawn = false;
                    continue;
                }
                drawn = false;
                continue;
            }
            // 确认页只显示固定文案
            screen_show(0, "是否更新固件", "否  是");
            drawn = false;
            continue;
        }

        // 配网键长按：进入 OTA（WiFi 未连接则只提示，不进确认页）
        if (take_prov_long_press()) {
            if (WiFi.status() != WL_CONNECTED) {
                set_hint("先连上WiFi");
                Serial.println("OTA：WiFi未连接");
            } else {
                enter_ota_confirm(c);
                drawn = false;
                continue;
            }
        }

        // 配网键短按打断是业务最高优先：先于录音键和当前状态处理。
        if (take_prov_short_press()) {
            Serial.println("配网键：打断当前流程，进入配网");
            discard_reply_until_record = true;
            uint32_t old_sid = session_id.load();
            session_id.fetch_add(1);  // 让上传任务把这一轮当成旧会话，中止时不要补发 audio_end
            // cancel 必须带旧会话 id；先 ++ 再 cancel 会把新 id 发给服务器
            ws_send_ctrl("cancel", old_sid);
            back_to_idle(c, "进入配网");
            prov_active = true;
            if (websocket_started.load() && ws_mutex != NULL) {
                xSemaphoreTake(ws_mutex, portMAX_DELAY);
                webSocket.disconnect();
                xSemaphoreGive(ws_mutex);
            }
            WiFi.disconnect(false);
            run_provisioning();
            WiFi.mode(WIFI_STA);
            WiFi.setSleep(false);
            if (cfg_ssid[0] != '\0') WiFi.begin(cfg_ssid, cfg_pass);
            websocket_restart_with_saved_host();
            if (event_q) {
                Event drop;
                while (xQueueReceive(event_q, &drop, 0) == pdTRUE) {}
            }
            drawn = false;
            prov_short_press = false;
            prov_long_press = false;
            c.btn_held = false;
            c.pending_down = c.pending_up = false;
            continue;
        }

        uint32_t now = millis();
        VoiceState st = voice_state.load();

        if (got) {
            bool stale = (e.session != session_id.load()) &&
                         (e.type == EVT_UPLOAD_DONE || e.type == EVT_UPLOAD_FAILED ||
                          e.type == EVT_PLAY_DRAINED || e.type == EVT_BUSY || e.type == EVT_ERROR);
            if (e.type == EVT_BTN_DOWN) c.btn_held = true;
            if (e.type == EVT_BTN_UP) {
                // 松开事件若引脚仍是按下，当作抖动，不能把“按着”清掉
                if (digitalRead(BUTTON_PIN) == HIGH) c.btn_held = true;
                else c.btn_held = false;
            }

            if (stale) {
                // 旧会话
            } else if (e.type == EVT_WS_DISCONNECTED) {
                if (st == VOICE_PROCESSING || st == VOICE_PLAYING) {
                    // 不断回空闲死等；标记可续传，停本地播放，等重连后的 audio_start
                    // 必须清掉 reply_started，否则下一轮 PROCESSING 会立刻又 enter_playing，播空缓冲
                    expect_resume = true;
                    reply_started = false;
                    reply_end_seen = false;
                    reply_drained = false;
                    reply_is_opus = false;
                    reply_play = false;
                    player_off();
                    play_flush_req.fetch_add(1);
                    voice_state = VOICE_PROCESSING; // 用“等我想想”承接续传
                    // 重新起算等待超时，避免播放已超过 45 秒时一断线就误判“等待后端回复超时”
                    c.proc_start = millis();
                    c.upload_done = true;
                    c.upload_done_at = millis();
                    set_hint("重连中");
                    Serial.println("断线：等待续传");
                } else if (st == VOICE_RECORDING) {
                    // 录音中途断线：通知服务器丢掉半截，避免它还在 receiving
                    ws_send_ctrl("cancel", session_id.load());
                    back_to_idle(c, "WebSocket断开");
                }
            } else if (e.type == EVT_WS_CONNECTED) {
                ws_send_txt("{\"type\":\"hello\"}");
                // 已经连上，不要继续显示「重连中」。状态仍留在处理中，等续传的 audio_start。
                if (strcmp(status_hint, "重连中") == 0) set_hint("");
            } else {
                switch (st) {
                case VOICE_IDLE:
                    if (e.type == EVT_BTN_DOWN) {
                        if (!ws_connected.load()) {
                            set_hint(WiFi.status() == WL_CONNECTED ? "等待ws连接" : "WiFi重连中");
                            Serial.println("未连接服务器，忽略录音键");
                        } else {
                            start_recording(c);
                        }
                    } else if (e.type == EVT_REPLY_AUDIO_START) enter_playing(c); // 续传拉起
                    break;
                case VOICE_RECORDING:
                    if (e.type == EVT_BTN_UP) {
                        // 按住说话：只有按键真的松开才结束。引脚仍为高说明还按着。
                        if (digitalRead(BUTTON_PIN) == HIGH) {
                            Serial.println("松开事件但按键仍按下，继续录音");
                        } else {
                            stop_recording(c);
                        }
                    }
                    else if (e.type == EVT_UPLOAD_FAILED) {
                        discard_reply_until_record = true;
                        back_to_idle(c, "上传失败");
                    } else if (e.type == EVT_BUSY || e.type == EVT_ERROR) {
                        if (strcmp(status_hint, "没有收到音频") == 0) {
                            Serial.println("忽略：没有收到音频");
                        } else {
                            discard_reply_until_record = true;
                            back_to_idle(c, status_hint);
                        }
                    }
                    break;
                case VOICE_PROCESSING:
                    if (e.type == EVT_UPLOAD_DONE) { c.upload_done = true; c.upload_done_at = now; }
                    else if (e.type == EVT_UPLOAD_FAILED) {
                        discard_reply_until_record = true;
                        back_to_idle(c, "上传失败");
                    }
                    else if (e.type == EVT_REPLY_AUDIO_START) enter_playing(c);
                    else if (e.type == EVT_BUSY || e.type == EVT_ERROR) back_to_idle(c, status_hint);
                    else if (e.type == EVT_BTN_DOWN) {
                        // barge_in_to_record 里已经发 cancel，这里不要再发一次
                        barge_in_to_record(c);
                    }
                    else if (e.type == EVT_BTN_UP) c.pending_up = true;
                    break;
                case VOICE_PLAYING:
                    if (e.type == EVT_PLAY_DRAINED) {
                        if (!c.holding) { c.holding = true; c.hold_start = now; }
                    } else if (e.type == EVT_BTN_DOWN) {
                        barge_in_to_record(c);
                    } else if (e.type == EVT_BTN_UP) {
                        c.pending_up = true;
                    } else if (e.type == EVT_BUSY || e.type == EVT_ERROR) {
                        back_to_idle(c, status_hint);
                    }
                    break;
                }
            }
            st = voice_state.load();
        }

        // 本轮开头取的 now 可能早于同一轮里 start_recording 写下的 record_start。
        // 无符号相减会回绕，被误判成超过 30 秒，刚进入录音就结束。这里重新取时间。
        now = millis();

        if (st == VOICE_RECORDING && (now - c.record_start) >= MAX_RECORD_MS) {
            stop_recording(c);
        } else if (st == VOICE_PROCESSING) {
            // 处理中只响应新的按下事件（上面的 EVT_BTN_DOWN）。
            // 不要每轮看按键电平：断线等续传时也停在处理中，按键还按着就会发 cancel，把待续传的回答丢掉。
            if (reply_started.load()) {
                if (discard_reply_until_record.load()) {
                    reply_started = false;
                    back_to_idle(c, "配网打断后的旧回答");
                } else {
                    enter_playing(c);
                }
            } else if (c.upload_done && !upload_sent_audio.load()) {
                // 空录音结束，服务端会忽略且不回复，不要停在“等我想想”
                back_to_idle(c, "没有录到声音");
            } else if (!c.upload_done && (now - c.proc_start) >= UPLOAD_TIMEOUT_MS) {
                back_to_idle(c, "等待音频上传超时");
            } else if (c.upload_done && (now - c.upload_done_at) >= (
                           expect_resume.load() ? (REPLY_WAIT_TIMEOUT_MS + 30000UL) : REPLY_WAIT_TIMEOUT_MS)) {
                // 断线续传再多等 30 秒；仍没有 audio_start 就回空闲，避免一直卡在「重连中」
                back_to_idle(c, expect_resume.load() ? "等待续传超时" : "等待后端回复超时");
            }
        } else if (st == VOICE_PLAYING) {
            if (reply_drained.load() && !c.holding) { c.holding = true; c.hold_start = now; }
            // 字幕跟着已经播出去的音频走：正在说的那个字放在屏幕正中间。
            // 句与句之间的时长不同，滚动就会有快慢。
            c.scroll_x = subtitle_scroll_x();
            if (reply_drained.load() || c.holding) c.scroll_done = true;
            if ((now - c.play_start) >= PLAY_TIMEOUT_MS) {
                if (!c.holding) { c.holding = true; c.hold_start = now; reply_play = false; player_off(); }
            }
            if (c.holding && c.scroll_done) {
                if (!c.both_done) { c.both_done = true; c.both_done_at = now; }
                if (now - c.both_done_at >= PLAY_HOLD_MS) back_to_idle(c, "播放结束");
            }
        }
        st = voice_state.load();

        snprintf(line1, sizeof(line1), "%s   %s",
                 (WiFi.status() == WL_CONNECTED) ? "WiFi OK" : "WiFi OFF",
                 ws_connected.load() ? "WS OK" : "WS OFF");

        int x = 0;
        switch (st) {
        case VOICE_IDLE:
            // 没连上路由器时，空闲提示改成重连；路由器在、WebSocket 不在时，提示等 WS。
            if (WiFi.status() != WL_CONNECTED) {
                snprintf(line2, sizeof(line2), "WiFi重连中");
            } else if (!ws_connected.load()) {
                snprintf(line2, sizeof(line2), "等待ws连接");
            } else if (status_hint[0]) {
                snprintf(line2, sizeof(line2), "%s", status_hint);
            } else {
                snprintf(line2, sizeof(line2), "按下开关跟我聊天吧");
            }
            break;
        case VOICE_RECORDING:
            snprintf(line2, sizeof(line2), "录音中");
            break;
        case VOICE_PROCESSING: {
            xSemaphoreTake(text_mutex, portMAX_DELAY);
            bool has = message[0] != '\0';
            if (has) snprintf(line2, sizeof(line2), "%s", message);
            else if (status_hint[0]) snprintf(line2, sizeof(line2), "%s", status_hint);
            else snprintf(line2, sizeof(line2), "等我想想...");
            xSemaphoreGive(text_mutex);
            break;
        }
        case VOICE_PLAYING:
            xSemaphoreTake(text_mutex, portMAX_DELAY);
            snprintf(line2, sizeof(line2), "%s", message);
            xSemaphoreGive(text_mutex);
            x = c.scroll_x;
            break;
        case VOICE_OTA_CONFIRM:
            snprintf(line2, sizeof(line2), "否  是");
            break;
        case VOICE_OTA_UPDATING:
            snprintf(line2, sizeof(line2), "更新中");
            break;
        }
        if (!drawn || x != last_x || strcmp(line1, last_l1) != 0 || strcmp(line2, last_l2) != 0) {
            screen_show(x, line1, line2);
            drawn = true;
            last_x = x;
            strcpy(last_l1, line1);
            strcpy(last_l2, line2);
        }
    }
}

// ============================================================
// 创建对象
// ============================================================
static bool alloc_audio_buffers() {
    bool use_ps = false;
#if defined(BOARD_HAS_PSRAM) || defined(CONFIG_SPIRAM)
    if (psramFound()) use_ps = true;
#endif
    audio_blocks = use_ps ? AUDIO_SAMPLES_LENGTH_PSRAM : AUDIO_SAMPLES_LENGTH_IRAM;
    size_t samples_bytes = (size_t)audio_blocks * AUDIO_SAMPLES * sizeof(int16_t);
    size_t meta_bytes = (size_t)audio_blocks * sizeof(size_t);
    size_t sess_bytes = (size_t)audio_blocks * sizeof(uint32_t);

    auto try_alloc = [](size_t n, bool prefer_ps) -> void* {
        void* p = nullptr;
#if defined(BOARD_HAS_PSRAM) || defined(CONFIG_SPIRAM)
        if (prefer_ps) p = ps_malloc(n);
#endif
        if (!p) p = malloc(n);
        return p;
    };

    samples_flat = (int16_t*)try_alloc(samples_bytes, use_ps);
    chunk_bytes = (size_t*)try_alloc(meta_bytes, use_ps);
    chunk_session = (uint32_t*)try_alloc(sess_bytes, use_ps);
    discard_buf = (int16_t*)try_alloc(AUDIO_CHUNK_BYTES, use_ps);

    if (!samples_flat || !chunk_bytes || !chunk_session || !discard_buf) {
        Serial.println("音频缓冲分配失败");
        return false;
    }
    memset(samples_flat, 0, samples_bytes);
    memset(chunk_bytes, 0, meta_bytes);
    memset(chunk_session, 0, sess_bytes);
    Serial.printf("音频块=%u PSRAM=%s\n", (unsigned)audio_blocks, use_ps ? "yes" : "no");
    return true;
}

static bool rtos_objects_create() {
    if (!alloc_audio_buffers()) return false;

    event_q = xQueueCreate(16, sizeof(Event));
    free_q = xQueueCreate(audio_blocks, sizeof(uint8_t));
    filled_q = xQueueCreate(audio_blocks, sizeof(uint8_t));
    upload_cmd_q = xQueueCreate(2, sizeof(uint32_t));
    ws_mutex = xSemaphoreCreateMutex();
    text_mutex = xSemaphoreCreateMutex();
    // 有 PSRAM：播放缓冲 64KB 放 PSRAM。没有：用 48KB 内部内存（约 1.5 秒），对齐后端 1.5 秒提前量。24KB 只有约 0.75 秒，提前发来的音频会被丢掉。
    play_stream_bytes = PLAY_STREAM_BYTES_IRAM;
#if defined(BOARD_HAS_PSRAM) || defined(CONFIG_SPIRAM)
    if (psramFound()) play_stream_bytes = PLAY_STREAM_BYTES_PSRAM;
#endif
    play_stream = NULL;
#if defined(BOARD_HAS_PSRAM) || defined(CONFIG_SPIRAM)
    if (psramFound()) {
        play_stream = xStreamBufferCreateWithCaps(play_stream_bytes, 1, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    }
#endif
    if (play_stream == NULL) {
        play_stream = xStreamBufferCreate(play_stream_bytes, 1);
    }
    Serial.printf("播放缓冲=%u PSRAM流=%s\n",
                  (unsigned)play_stream_bytes,
                  (play_stream_bytes == PLAY_STREAM_BYTES_PSRAM) ? "yes" : "no");
    if (!event_q || !free_q || !filled_q || !upload_cmd_q || !ws_mutex || !text_mutex || !play_stream) {
        Serial.println("FreeRTOS对象创建失败");
        return false;
    }
    for (uint8_t i = 0; i < audio_blocks; i++) xQueueSend(free_q, &i, 0);
    message[0] = '\0';
    status_hint[0] = '\0';
    return true;
}


static bool create_task(TaskFunction_t fn, const char* name, uint32_t stack, UBaseType_t prio, TaskHandle_t* out_handle) {
    TaskHandle_t handle = NULL;
    BaseType_t ok = xTaskCreate(fn, name, stack, NULL, prio, &handle);
    if (out_handle) *out_handle = (ok == pdPASS) ? handle : NULL;
    if (ok != pdPASS) {
        Serial.printf("任务创建失败: %s 栈=%u 内部空闲=%u 最大块=%u\n",
                      name, (unsigned)stack,
                      (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                      (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
        return false;
    }
    return true;
}

static void FreertosTaskCreate() {
    // UploadTask 提前建，栈仍是 8KB。提前建是为了先拿到一块连续内部内存。
    create_task(WiFiTask,    "WiFiTask",    3072, 2, &th_wifi);
    create_task(task_button, "button_task", 3072, 3, &th_button);
    upload_task_ok = create_task(UploadTask,  "UploadTask",  8192, 4, &th_upload);
    create_task(PlayerTask,  "PlayerTask",  4096, 5, &th_player);
    create_task(task_voice,  "voice_task",  8192, 4, &th_voice);
    create_task(AudioTask,   "AudioTask",   8192, 5, &th_audio);
    if (!upload_task_ok.load()) {
        Serial.println("警告：UploadTask 未就绪，录音无法上传");
    }
}

void setup() {
    Serial.begin(115200);
    delay(1000);
    Serial.println("ESP32-S3 AI语音助手 v2 启动");
    Serial.printf("当前固件版本: %u\n", (unsigned)FIRMWARE_VERSION);
    print_and_save_reset_reason();
    Serial.printf("loop栈=%u 内部空闲=%u 内部最大块=%u PSRAM空闲=%u PSRAM检测到=%s\n",
                  (unsigned)getArduinoLoopTaskStackSize(),
                  (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                  (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
                  (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
                  psramFound() ? "yes" : "no");
    ensure_opus_decoder();
    // 下面两处故意停住发生在登记 loopTask 之前；delay 会让出 CPU，默认空闲看门狗不会反复复位
    if (!rtos_objects_create()) { while (1) delay(1000); }
    player_init();
    audio_init();
    oled_init();
    WIFI_init();
    websocket_init();
    FreertosTaskCreate();
    twdt_arm_after_tasks();
}

void loop() {
    twdt_feed();
    // WiFi 没拿到 IP 之前不要去连 WebSocket，否则库会把失败的尝试也报成「WebSocket断开」。
    if (!prov_active.load() && WiFi.status() == WL_CONNECTED) {
        websocket_ensure_begun();
        xSemaphoreTake(ws_mutex, portMAX_DELAY);
        webSocket.loop();
        xSemaphoreGive(ws_mutex);
    }
    vTaskDelay(1);
}
