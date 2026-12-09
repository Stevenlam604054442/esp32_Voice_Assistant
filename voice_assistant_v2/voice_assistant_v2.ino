// ============================================================
// ESP32-S3 AI智能语音助手 —— 设备端 v2（Arduino）
//
// 相对优化版的关键修正（见 review_10.md）：
// 1. 上下行控制帧统一为 JSON（带 id）；二进制仍是 PCM
// 2. 处理 busy/error：立刻回空闲并提示，不再干等到超时
// 3. 断线后续传：空闲时若收到 audio_start，仍进入播放（不再丢二进制）
// 4. 播放中按键：先发 cancel，再开始新录音（真正打断）
// 5. 录音块与丢弃缓冲优先放 PSRAM（N16R8 有 8MB）
// 6. WiFi/服务器地址放到 secrets.h，源码不再硬编码密码
// ============================================================
#include <Wire.h>
#include <U8g2lib.h>
#include <Arduino.h>
#include <WiFi.h>
#include <ESP_I2S.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "freertos/queue.h"
#include "freertos/stream_buffer.h"
#include <WebSocketsClient.h>
#include <atomic>
#include <string.h>
#include <stdlib.h>
#include "secrets.h"

struct Ctrl;

// ============================================================
// 参数
// ============================================================
#define OLED_BUF_LEN 2048
#define BUTTON_PIN 46
#define I2S_SCK  4
#define I2S_WS   5
#define I2S_SD   6
#define AUDIO_SAMPLES 2048
// 有 PSRAM 时用更多块，降低上传抖动时的丢块
#define AUDIO_SAMPLES_LENGTH_PSRAM 48
#define AUDIO_SAMPLES_LENGTH_IRAM  16
#define AUDIO_CHUNK_BYTES (AUDIO_SAMPLES * sizeof(int16_t))
#define OLED_SCL 17
#define OLED_SDA 18
#define PLAYER_SD   10
#define PLAYER_DIN  11
#define PLAYER_BCLK 12
#define PLAYER_LRC  13
#define PLAYER_VOLUME 0.1f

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
static const size_t   PLAY_STREAM_BYTES     = 65536; // ~2 秒，样品改放 PSRAM 后内部堆更宽裕
static const size_t   PLAY_PREBUFFER_BYTES  = 8000;  // 约 0.25 秒，攒够再开播。原来 0.5 秒会推迟出声
static const uint32_t DRAIN_GRACE_MS        = 200;  // 一块采集约 128ms，留一点余量即可

// ============================================================
// 状态与事件
// ============================================================
enum VoiceState { VOICE_IDLE, VOICE_RECORDING, VOICE_PROCESSING, VOICE_PLAYING };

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
static std::atomic<uint32_t> play_written_bytes{0}; // 本次 audio_start 之后真正写进 I2S 的字节
static std::atomic<uint32_t> play_base_bytes{0};    // 续传时服务器已经发过的字节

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

static inline int16_t* sample_block(uint8_t idx) {
    return samples_flat + ((size_t)idx * AUDIO_SAMPLES);
}

// ============================================================
// JSON 小解析（不引入 ArduinoJson）
// ============================================================
static bool json_find_key(const char* json, const char* key, const char** value_start) {
    char pat[48];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(json, pat);
    if (!p) return false;
    p = strchr(p + strlen(pat), ':');
    if (!p) return false;
    p++;
    while (*p == ' ' || *p == '\t') p++;
    *value_start = p;
    return true;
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
static void post_event(EventType t) {
    Event e{t, session_id.load()};
    if (event_q) xQueueSend(event_q, &e, 0);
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

static void WIFI_init() {
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    Serial.println("WiFi开始连接...");
}

static void WiFiTask(void *pvParameters) {
    bool last = false;
    for (;;) {
        bool now = (WiFi.status() == WL_CONNECTED);
        if (now != last) {
            if (now) { Serial.print("WiFi连接成功，IP: "); Serial.println(WiFi.localIP()); }
            else       Serial.println("WiFi断开");
            last = now;
        }
        if (!now) WiFi.reconnect();
        vTaskDelay(pdMS_TO_TICKS(3000));
    }
}

// ============================================================
// WebSocket
// ============================================================
static void push_reply_audio(const uint8_t* payload, size_t length) {
    // v2：只要已收到 audio_start（reply_started），就收；允许从空闲被拉进播放
    if (payload == NULL || !reply_started.load()) return;
    size_t n = length / 2;
    int16_t tmp[128];
    size_t i = 0;
    while (i < n) {
        size_t c = n - i;
        if (c > 128) c = 128;
        for (size_t k = 0; k < c; k++) {
            int16_t s;
            memcpy(&s, payload + (i + k) * 2, sizeof(s));
            tmp[k] = (int16_t)(s * PLAYER_VOLUME);
        }
        size_t sent = xStreamBufferSend(play_stream, tmp, c * 2, 0);
        if (sent < c * 2) play_dropped_bytes += (uint32_t)(c * 2 - sent);
        i += c;
    }
}

static void handle_ctrl_json(const char* json) {
    char typ[32];
    if (!json_get_string(json, "type", typ, sizeof(typ))) return;

    if (strcmp(typ, "audio_start") == 0) {
        Serial.println("准备接收音频");
        reply_started = true;
        reply_end_seen = false;
        reply_drained = false;
        play_written_bytes = 0;
        play_base_bytes = (uint32_t)json_get_long(json, "pcm_offset", 0);
        xSemaphoreTake(text_mutex, portMAX_DELAY);
        sub_cue_count = 0;
        xSemaphoreGive(text_mutex);
        post_event(EVT_REPLY_AUDIO_START);
    } else if (strcmp(typ, "audio_end") == 0) {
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
        if (!json_get_string(json, "msg", msg, sizeof(msg))) strncpy(msg, "服务器忙", sizeof(msg));
        set_hint(msg);
        post_event(EVT_BUSY);
    } else if (strcmp(typ, "error") == 0) {
        char msg[64];
        if (!json_get_string(json, "msg", msg, sizeof(msg))) strncpy(msg, "服务器错误", sizeof(msg));
        set_hint(msg);
        store_message_cstr(msg);
        post_event(EVT_ERROR);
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
        Serial.println("WebSocket断开");
        ws_connected = false;
        post_event(EVT_WS_DISCONNECTED);
        break;
    case WStype_ERROR:
        Serial.println("WebSocket发生错误");
        ws_connected = false;
        break;
    case WStype_TEXT: {
        // 兼容：仍接受旧的纯文本协议，方便对照
        if (length == 11 && memcmp(payload, "audio_start", 11) == 0) {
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
        // JSON
        char* buf = (char*)malloc(length + 1);
        if (!buf) break;
        memcpy(buf, payload, length);
        buf[length] = '\0';
        handle_ctrl_json(buf);
        free(buf);
        break;
    }
    case WStype_BIN:
        push_reply_audio(payload, length);
        break;
    default:
        break;
    }
}

static void websocket_init() {
    webSocket.begin(SERVER_HOST, SERVER_PORT, "/ws");
    webSocket.onEvent(websocket_event_handler);
    webSocket.setReconnectInterval(5000);
    Serial.println("WebSocket启动");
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
    xSemaphoreTake(ws_mutex, portMAX_DELAY);
    if (ws_connected.load()) ok = webSocket.sendBIN(p, n);
    xSemaphoreGive(ws_mutex);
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
    bool raw_last = digitalRead(BUTTON_PIN);
    bool stable = raw_last;
    uint32_t changed_at = millis();
    for (;;) {
        bool raw = digitalRead(BUTTON_PIN);
        uint32_t now = millis();
        if (raw != raw_last) { raw_last = raw; changed_at = now; }
        if (raw != stable && (now - changed_at) >= DEBOUNCE_MS) {
            stable = raw;
            if (stable == HIGH) { Serial.println("按钮按下"); post_event(EVT_BTN_DOWN); }
            else                { Serial.println("按钮松开"); post_event(EVT_BTN_UP); }
        }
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
            discarded_chunks++;
        }
    }
}

// ============================================================
// 上传
// ============================================================
static void UploadTask(void *pvParameters) {
    uint32_t my_session;
    for (;;) {
        if (xQueueReceive(upload_cmd_q, &my_session, portMAX_DELAY) != pdTRUE) continue;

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
            if (session_id.load() == my_session) ws_send_ctrl("audio_end", my_session);
            continue;
        }

        if (failed) {
            uint8_t idx;
            while (xQueueReceive(filled_q, &idx, 0) == pdTRUE) xQueueSend(free_q, &idx, 0);
            if (session_id.load() == my_session) ws_send_ctrl("audio_end", my_session);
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
        uint32_t f = play_flush_req.load();
        if (f != flush_seen) {
            flush_seen = f;
            pending = 0;
            pending_off = 0;
            primed = false;
            while (xStreamBufferReceive(play_stream, buf, sizeof(buf), 0) > 0) {}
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
                play_written_bytes += (uint32_t)w;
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
    upload_abort = false;
    upload_stop = false;
    reply_started = false;
    reply_end_seen = false;
    reply_drained = false;
    reply_play = false;
    expect_resume = false;
    play_flush_req++;
    discarded_chunks = 0;
    play_dropped_bytes = 0;
    set_hint("");
    store_message_cstr("");

    uint32_t s = session_id.load();
    upload_sent_audio = false;
    xQueueSend(upload_cmd_q, &s, 0);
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
    reply_started = false;
    reply_play = false;
    expect_resume = false;
    play_flush_req++;
    player_off();
    voice_state = VOICE_IDLE;
    Serial.printf("回到空闲状态（%s）丢块=%u 播放丢字节=%u\n", why,
                  (unsigned)discarded_chunks.load(), (unsigned)play_dropped_bytes.load());

    // 回到空闲就停在空闲。按键还按着也不自动再录音，等下一次按下事件。
    c.pending_down = c.pending_up = false;
}

static void barge_in_to_record(Ctrl& c) {
    // 播放中打断：通知服务器取消，再开新录音
    ws_send_ctrl("cancel", session_id.load());
    capture_enabled = false;
    upload_abort = true;
    reply_started = false;
    reply_end_seen = false;
    reply_play = false;
    play_flush_req++;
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
        Event e;
        bool got = (xQueueReceive(event_q, &e, pdMS_TO_TICKS(DISPLAY_PERIOD_MS)) == pdTRUE);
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
                    expect_resume = true;
                    reply_play = false;
                    player_off();
                    play_flush_req++;
                    voice_state = VOICE_PROCESSING; // 用“等我想想”承接续传
                    set_hint("重连中");
                    Serial.println("断线：等待续传");
                } else if (st == VOICE_RECORDING) {
                    back_to_idle(c, "WebSocket断开");
                }
            } else if (e.type == EVT_WS_CONNECTED) {
                ws_send_txt("{\"type\":\"hello\"}");
                // 已经连上，不要继续显示「重连中」。状态仍留在处理中，等续传的 audio_start。
                if (strcmp(status_hint, "重连中") == 0) set_hint("");
            } else {
                switch (st) {
                case VOICE_IDLE:
                    if (e.type == EVT_BTN_DOWN) start_recording(c);
                    else if (e.type == EVT_REPLY_AUDIO_START) enter_playing(c); // 续传拉起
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
                    else if (e.type == EVT_UPLOAD_FAILED) back_to_idle(c, "上传失败");
                    else if (e.type == EVT_BUSY || e.type == EVT_ERROR) {
                        if (strcmp(status_hint, "没有收到音频") == 0) {
                            Serial.println("忽略：没有收到音频");
                        } else {
                            back_to_idle(c, status_hint);
                        }
                    }
                    break;
                case VOICE_PROCESSING:
                    if (e.type == EVT_UPLOAD_DONE) { c.upload_done = true; c.upload_done_at = now; }
                    else if (e.type == EVT_UPLOAD_FAILED) back_to_idle(c, "上传失败");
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
                enter_playing(c);
            } else if (c.upload_done && !upload_sent_audio.load()) {
                // 空录音结束，服务端会忽略且不回复，不要停在“等我想想”
                back_to_idle(c, "没有录到声音");
            } else if (!c.upload_done && (now - c.proc_start) >= UPLOAD_TIMEOUT_MS) {
                back_to_idle(c, "等待音频上传超时");
            } else if (c.upload_done && (now - c.upload_done_at) >= REPLY_WAIT_TIMEOUT_MS) {
                back_to_idle(c, "等待后端回复超时");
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

        if (WiFi.status() == WL_CONNECTED) snprintf(line1, sizeof(line1), "WiFi OK %ddBm", (int)WiFi.RSSI());
        else                               snprintf(line1, sizeof(line1), "WiFi OFF");

        int x = 0;
        switch (st) {
        case VOICE_IDLE:
            if (status_hint[0]) snprintf(line2, sizeof(line2), "%s", status_hint);
            else snprintf(line2, sizeof(line2), "按下开关跟我聊天吧");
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
    play_stream = xStreamBufferCreate(PLAY_STREAM_BYTES, 1);
    if (!event_q || !free_q || !filled_q || !upload_cmd_q || !ws_mutex || !text_mutex || !play_stream) {
        Serial.println("FreeRTOS对象创建失败");
        return false;
    }
    for (uint8_t i = 0; i < audio_blocks; i++) xQueueSend(free_q, &i, 0);
    message[0] = '\0';
    status_hint[0] = '\0';
    return true;
}

static void create_task(TaskFunction_t fn, const char* name, uint32_t stack, UBaseType_t prio) {
    if (xTaskCreate(fn, name, stack, NULL, prio, NULL) != pdPASS) {
        Serial.printf("任务创建失败: %s\n", name);
    }
}

static void FreertosTaskCreate() {
    create_task(WiFiTask,    "WiFiTask",    3072, 2);
    create_task(task_button, "button_task", 3072, 3);
    create_task(task_voice,  "voice_task",  8192, 4);
    create_task(AudioTask,   "AudioTask",   8192, 5);
    create_task(UploadTask,  "UploadTask",  8192, 4);
    create_task(PlayerTask,  "PlayerTask",  4096, 5);
}

void setup() {
    Serial.begin(115200);
    delay(1000);
    Serial.println("ESP32-S3 AI语音助手 v2 启动");
    if (!rtos_objects_create()) { while (1) delay(1000); }
    player_init();
    audio_init();
    oled_init();
    WIFI_init();
    websocket_init();
    FreertosTaskCreate();
}

void loop() {
    xSemaphoreTake(ws_mutex, portMAX_DELAY);
    webSocket.loop();
    xSemaphoreGive(ws_mutex);
    vTaskDelay(1);
}
