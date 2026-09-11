#include <Wire.h>
#include <U8g2lib.h>
#include <Arduino.h>
#include <WiFi.h>
#include <ArduinoJson.h>
#include <ESP_I2S.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "freertos/queue.h"
#include <WebSocketsClient.h>
#include <math.h>
// ============================================================
// 参数
// ============================================================

#define OLED_BUF_LEN 2048
#define BUTTON_PIN 46
#define I2S_SCK  4
#define I2S_WS   5
#define I2S_SD   6
#define AUDIO_SAMPLES 2048
#define AUDIO_SAMPLES_LENGTH 16
#define OLED_SCL 17
#define OLED_SDA 18
#define SERVER_URL "192.168.7.103"
#define SERVER_URL_port 8000
#define PLAYER_SD   10
#define PLAYER_DIN  11
#define PLAYER_BCLK 12
#define PLAYER_LRC  13
#define PLAYER_VOLUME 0.2f
// ============================================================
// 设备状态
// ============================================================

enum VoiceState
{
    VOICE_IDLE,       // 空闲
    VOICE_RECORDING,  // 录音
    VOICE_PROCESSING, // 服务器处理
    VOICE_PLAYING     // 播放回答
};

VoiceState voice_state = VOICE_IDLE;
// ============================================================
// 全局变量
// ============================================================

bool WIFI_state;

bool record_state=0;

bool upload_state=0;

bool message_change;//消息更新

bool websocket_connected = false;

bool player_receiving = false;

String wifiText;

int16_t samples[AUDIO_SAMPLES_LENGTH][AUDIO_SAMPLES];

char message[OLED_BUF_LEN];

I2SClass I2S;

I2SClass I2SPlayer;

enum AudioBufferState
{
    BUFFER_EMPTY,
    BUFFER_RECORD,
    BUFFER_UPLOAD
};

AudioBufferState audio_samples_state[AUDIO_SAMPLES_LENGTH];

WebSocketsClient webSocket;

U8G2_SH1106_128X32_VISIONOX_F_HW_I2C u8g2(
        U8G2_R0,
        /* reset=*/ U8X8_PIN_NONE,
        OLED_SCL,
        OLED_SDA
    );
// ============================================================
// FreeRTOS队列
// ============================================================

QueueHandle_t myQueue= xQueueCreate(16, sizeof(uint8_t));

// ============================================================
// FreeRTOS信号量
// ============================================================

SemaphoreHandle_t screenmessage_SendSemaphore =
    xSemaphoreCreateBinary();//屏幕显示许可

SemaphoreHandle_t messageGive_SendSemaphore =
    xSemaphoreCreateBinary();//缓冲区修改许可

SemaphoreHandle_t voice_StartSemaphore =
    xSemaphoreCreateBinary();//开始录音

SemaphoreHandle_t voice_StopSemaphore =
    xSemaphoreCreateBinary();//停止录音

SemaphoreHandle_t record_StartSemaphore =
    xSemaphoreCreateBinary();//录音任务启动

SemaphoreHandle_t upload_StartSemaphore =
    xSemaphoreCreateBinary();//upload任务启动
    
// ============================================================
// WiFi
// ============================================================

const char* ssid = "Mi 10";

const char* password =
    "88888888";

// ============================================================
// OLED显示
// ============================================================

void screen_show(
    int x,
    const char* wifi_Text,
    const char* context
)
{
    u8g2.clearBuffer();

    // 第一行
    u8g2.drawUTF8(
        0,
        12,
        wifi_Text
    );

    // 第二行
    u8g2.drawUTF8(
        x,
        30,
        context
    );

    u8g2.sendBuffer();
}

void websocket_init()
{
    webSocket.begin(
        SERVER_URL,
        SERVER_URL_port,
        "/ws"
    );

    webSocket.onEvent(
        websocket_event_handler
    );

    webSocket.setReconnectInterval(
        5000
    );

    Serial.println("WebSocket启动");
}

void websocket_event_handler(
    WStype_t type,
    uint8_t * payload,
    size_t length
)
{
    switch(type)
    {
        case WStype_CONNECTED:
        {
            Serial.println("WebSocket连接成功");
            websocket_connected = true;
            break;
        }

        case WStype_DISCONNECTED:
        {
            Serial.println("WebSocket断开");
            websocket_connected = false;
            voice_state = VOICE_IDLE;
            break;
        }

        case WStype_ERROR:
        {
            Serial.println("WebSocket发生错误");
            websocket_connected = false;
            break;
        }

        // ==========================================
        // 收到文本消息
        // ==========================================
        case WStype_TEXT:
        {
            Serial.print("收到文本：");
            Serial.println((char *)payload);
            String text = (char *)payload;
            if (text == "audio_start")
            {
                Serial.println("准备接收音频");
                player_on();
                player_receiving = true;
            }
            else if (text == "audio_end")
            {
                Serial.println("音频接收完成");
                player_off();
                vTaskDelay(
                        pdMS_TO_TICKS(500)
                    );
                player_receiving = false;
            }
            else if(text.startsWith("ASR:"))
            {
                snprintf(
                    message,
                    OLED_BUF_LEN,
                    "%s",
                    text.substring(4).c_str()
                );
                Serial.print("用户说：");
                Serial.println(text.substring(4));

            }
            else if(text.startsWith("AI:"))
            {
                snprintf(
                    message,
                    OLED_BUF_LEN,
                    "%s",
                    text.substring(3).c_str()
                );

                Serial.print("AI回答：");
                Serial.println(text.substring(3));
            }

            break;
        }

        // ==========================================
        // 收到二进制音频
        // ==========================================
        case WStype_BIN:
        {
                    Serial.printf(
                "========== 收到二进制数据 ==========\n"
            );

            Serial.printf(
                "长度：%d bytes\n",
                length
            );

            Serial.printf(
                "player_receiving = %d\n",
                player_receiving
            );

            // 不管状态，先看看有没有收到数据
            if (length > 0)
            {
                Serial.println("开始写入 I2S...");

                int16_t *audio = (int16_t *)payload;

                for (int i = 0; i < length / 2; i++)
                {
                    audio[i] = (int16_t)(audio[i] * PLAYER_VOLUME);
                }

                size_t written = I2SPlayer.write(
                    payload,
                    length
                );

                Serial.printf(
                    "I2S写入：%d/%d bytes\n",
                    written,
                    length
                );
            }

            break;
        }


        default:
        {
            break;
        }
    }
}

void WIFI_state_show()
{
    if(WIFI_state==1)wifiText="WiFi OK " +String(WiFi.RSSI()) +"dBm";
    else wifiText="WiFi OFF";
}

void WIFI_init()
{
     WiFi.begin(
        ssid,
        password
    );


    Serial.println(
        "等待WiFi..."
    );

    while (
        WiFi.status() != WL_CONNECTED
    )
    {
        delay(500);

        Serial.print(
            "."
        );
    }


    Serial.println(
        "WiFi连接成功"
    );


    Serial.print(
        "IP地址: "
    );


    Serial.println(
        WiFi.localIP()
    );

}

void WiFiTask(void *pvParameters)
{
    while (1)
    {
        if (WiFi.status() != WL_CONNECTED)
        {
            Serial.println("WiFi断开");
            WIFI_state=0;
            WiFi.reconnect();
        }
        else{
            WIFI_state=1;
        }
        WIFI_state_show();
        vTaskDelay(
            pdMS_TO_TICKS(3000)
        );
    }
}

void task_button(void *pvParameters)
{
    pinMode(
        BUTTON_PIN,
        INPUT_PULLDOWN
    );

    bool lastState = LOW;

    while (1)
    {
        bool currentState =
            digitalRead(BUTTON_PIN);

        // 按下
        if (
            lastState == LOW &&
            currentState == HIGH
        )
        {
            Serial.println(
                "按钮按下"
            );
            vTaskDelay(
                pdMS_TO_TICKS(100)
            );
            if(digitalRead(BUTTON_PIN)==HIGH)
            xSemaphoreGive(
                voice_StartSemaphore
            );
        }

        // 松开
        if (
            lastState == HIGH &&
            currentState == LOW
        )
        {
            Serial.println(
                "按钮松开"
            );
            vTaskDelay(
                pdMS_TO_TICKS(100)
            );
            if(digitalRead(BUTTON_PIN)==LOW)
            xSemaphoreGive(
                voice_StopSemaphore
            );
        }

        lastState = currentState;

        vTaskDelay(
            pdMS_TO_TICKS(20)
        );
    }
}

void task_voice(void *pvParameters)
{
    

    while (1)
    {
        switch (voice_state)
        {
            case VOICE_IDLE:
                screen_show(0,wifiText.c_str(),"按下开关跟我聊天吧");
                if (
                    xSemaphoreTake(
                        voice_StartSemaphore,
                        20
                    ) == pdPASS
                )
                {
                    Serial.println(
                        "进入录音状态"
                    );
                    record_state=1;
                    upload_state=1;
                    voice_state = VOICE_RECORDING;
                }

                break;


            case VOICE_RECORDING:
                
                xSemaphoreGive(
                    record_StartSemaphore
                );
                xSemaphoreGive(
                    upload_StartSemaphore
                );
                Serial.println(
                    "正在录音..."
                );
                screen_show(0,wifiText.c_str(),"录音中");
                // 暂时先等待松开

                if (
                    xSemaphoreTake(
                        voice_StopSemaphore,
                        pdMS_TO_TICKS(30000)
                    ) == pdPASS
                ){
                    Serial.println("收到停止录音信号");
                    
                }
                
                Serial.println(
                    "录音结束"
                );

                    record_state=0;

                
                voice_state = VOICE_PROCESSING;
                Serial.println(
                    "服务器处理中..."
                );

                break;


            case VOICE_PROCESSING:
            {
                // Serial.println(
                //     "服务器处理中..."
                // );
                uint32_t startTime = millis();
                screen_show(0,wifiText.c_str(),"等我想想...");
                for(uint8_t x=0;x<AUDIO_SAMPLES_LENGTH;x++){
                    while(audio_samples_state[x]==BUFFER_RECORD){
                        if(millis() - startTime > 20000)
                        {
                            Serial.println("等待音频上传超时");
                            audio_samples_state[x] = BUFFER_EMPTY;
                            voice_state = VOICE_IDLE;
                            break;
                        }
                        vTaskDelay(
                        pdMS_TO_TICKS(100)
                    );                   
                    }
                    audio_samples_state[x]=BUFFER_EMPTY; 
                }
                if(upload_state==1){
                    upload_state=0;
                }
                
                vTaskDelay(
                        pdMS_TO_TICKS(100)
                    ); 
                if(player_receiving == true)voice_state = VOICE_PLAYING;
            }
                break;


            case VOICE_PLAYING:
            {
                Serial.println(
                    "正在播放..."
                );
                int x=0;
                bool showcomplete=false;
                uint32_t startTime = millis();
                screen_show(x,wifiText.c_str(),message);
                vTaskDelay(pdMS_TO_TICKS(50));
                while(player_receiving == true||showcomplete==false){
                    vTaskDelay(pdMS_TO_TICKS(1));
                    screen_show(x,wifiText.c_str(),message);
                    if(u8g2.getUTF8Width(message) + x >= 120)x-=1;
                    else showcomplete=true;
                    if(millis() - startTime > 120000)
                        {
                            Serial.println("等待语音播放超时");
                            player_receiving = false;
                            break;
                        }
                }
                vTaskDelay(pdMS_TO_TICKS(2000));
                voice_state = VOICE_IDLE;

                Serial.println(
                    "回到空闲状态"
                );
            }
                break;
        }
    }
}

void audio_init()
{
    I2S.setPins(
        I2S_SCK,
        I2S_WS,
        -1,
        I2S_SD
    );

    if (!I2S.begin(
        I2S_MODE_STD,
        16000,
        I2S_DATA_BIT_WIDTH_16BIT,
        I2S_SLOT_MODE_MONO
    ))
    {
        Serial.println("I2S启动失败");
        while (1);
    }

    Serial.println("I2S启动成功");
}

void player_init()
{
    pinMode(
        PLAYER_SD,
        OUTPUT
    );
    digitalWrite(PLAYER_SD,LOW);
    // 设置 I2S 引脚
    I2SPlayer.setPins(
        PLAYER_BCLK,   // BCLK
        PLAYER_LRC,    // LRC / WS
        PLAYER_DIN,     // DIN
        -1
    );

    // 初始化 I2S
    if (!I2SPlayer.begin(
            I2S_MODE_STD,
            16000,                         // 采样率
            I2S_DATA_BIT_WIDTH_16BIT,      // 16bit
            I2S_SLOT_MODE_MONO             // 单声道
        ))
    {
        Serial.println("播放器 I2S 初始化失败！");
        return;
    }
    
    Serial.println("播放器 I2S 初始化成功！");
}

void player_on()
{
    digitalWrite(PLAYER_SD,HIGH);
}

void player_off()
{
    digitalWrite(PLAYER_SD,LOW);
}

void oled_init()
{
    
    u8g2.begin();

    u8g2.enableUTF8Print();

    u8g2.setFont(
        u8g2_font_wqy12_t_gb2312
    );

}

bool audio_read(uint8_t x)
{
    size_t bytes_read = I2S.readBytes(
        (char*)samples[x],
        sizeof(samples[x])
    );

    if (bytes_read != sizeof(samples[x]))
    {
        Serial.println("音频读取失败");
        return false;
    }

    return true;
}

void AudioTask(void *pvParameters)
{
    while(1){
        if(
            xSemaphoreTake(
                record_StartSemaphore,
                portMAX_DELAY
            ) == pdPASS
        ){
            uint8_t x=0;
            while(record_state){
                if(audio_samples_state[x]==BUFFER_EMPTY){
                    if(audio_read(x))
                    {
                        audio_samples_state[x] = BUFFER_RECORD;

                        xQueueSend(
                            myQueue,
                            &x,
                            portMAX_DELAY
                        );
                    }
                }
                else
                {
                    vTaskDelay(
                        pdMS_TO_TICKS(10)
                    );
                }
                x++;
                if(x>=AUDIO_SAMPLES_LENGTH)x=0;
                vTaskDelay(
                    pdMS_TO_TICKS(10)
                );
            }
        }
    }
}

bool UploadAudioBuffer(uint8_t x)
{
    bool ret =
        webSocket.sendBIN(
            (uint8_t *)samples[x],
            AUDIO_SAMPLES * sizeof(int16_t)
        );

    if(ret)
    {
        audio_samples_state[x] = BUFFER_EMPTY;
        return true;
    }
    else
    {
        Serial.println(
            "WebSocket音频发送失败"
        );

        return false;
    }
}

void UploadTask(void *pvParameters)
{
    while(1)
    {
        if (
            xSemaphoreTake(
                upload_StartSemaphore,
                portMAX_DELAY
            ) == pdPASS
        ){
            Serial.println(
                "UploadTask收到音频"
            );
            // ★ 判断 WebSocket 是否连接
            if(!websocket_connected)
            {
                Serial.println(
                    "WebSocket未连接"
                );

                continue;
            }

            // ★ 告诉服务器：开始一段新的录音
            const char *start_msg =
                "{\"type\":\"audio_start\"}";

            webSocket.sendTXT(
                start_msg,
                strlen(start_msg)
            );

            uint8_t x=0; 

            while(upload_state){
                if(xQueueReceive(myQueue,&x,pdMS_TO_TICKS(100))== pdPASS){
                    UploadAudioBuffer(x);
                } 
                else
                {
                    vTaskDelay(
                        pdMS_TO_TICKS(10)
                    );
                }                
            }
            while(xQueueReceive(myQueue,&x,pdMS_TO_TICKS(500))== pdPASS){
                UploadAudioBuffer(x);
            }
            Serial.println(
                            "音频已全部上传"
            );
            // ★ 发送录音结束消息
            const char *end_msg =
                "{\"type\":\"audio_end\"}";

            webSocket.sendTXT(
                end_msg,
                strlen(end_msg)
            );


        }
    }

}

// ============================================================
// 创建任务
// ============================================================

void FreertosTaskCreate()
{

    xTaskCreate(
        WiFiTask,
        "WiFiTask",
        2048,
        NULL,
        2,
        NULL
    );
    xTaskCreate(
        task_button,
        "button_task",
        2048,
        NULL,
        3,
        NULL
    );
    xTaskCreate(
        task_voice,
        "voice_task",
        8192,
        NULL,
        4,
        NULL
    );
    xTaskCreate(
        AudioTask,
        "AudioTask",
        8192,
        NULL,
        5,
        NULL
    );

    xTaskCreate(
        UploadTask,
        "UploadTask",
        8192,
        NULL,
        4,
        NULL
    );
    xSemaphoreGive(
        messageGive_SendSemaphore
    );//初始化允许缓冲区修改
}


// ============================================================
// Setup
// ============================================================

void setup()
{
    // ========================================================
    // 串口
    // ========================================================

    Serial.begin(
        115200
    );
    delay(1000);
    Serial.println(
        "ESP32-S3 AI语音助手启动"
    );
    player_init();
    audio_init();
    oled_init();
    WIFI_init();
    websocket_init();
    
    // ========================================================
    // 创建FreeRTOS任务
    // ========================================================

    FreertosTaskCreate();

 
}


// ============================================================
// Loop
// ============================================================

void loop()
{
    webSocket.loop();
}