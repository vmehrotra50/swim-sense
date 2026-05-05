#include <Wire.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>

#define IS_LEFT_HAND true

#if IS_LEFT_HAND
  #define DEVICE_NAME "SwimBalance-L"
#else
  #define DEVICE_NAME "SwimBalance-R"
#endif

#define SERVICE_UUID        "4fafc201-1fb5-459e-8fcc-c5c9c331914b"
#define CHARACTERISTIC_UUID "beb5483e-36e1-4688-b7f5-ea07361b26a8"

#define MPU6050_ADDR 0x68

#define MPU6050_REG_PWR_MGMT_1   0x6B
#define MPU6050_REG_ACCEL_CONFIG 0x1C
#define MPU6050_REG_GYRO_CONFIG  0x1B
#define MPU6050_REG_SMPLRT_DIV   0x19
#define MPU6050_REG_CONFIG       0x1A
#define MPU6050_REG_ACCEL_XOUT_H 0x3B

#define SAMPLE_INTERVAL_MS 20

#define LED_PIN LED_BUILTIN

#define BATTERY_PIN A0

#define RING_BUF_SIZE 2000
#define PACKET_SIZE   20

#define FLUSH_BATCH_SIZE 5

BLEServer* pServer = nullptr;
BLECharacteristic* pCharacteristic = nullptr;
bool deviceConnected = false;
bool wasConnected = false;
uint8_t packetSequence = 0;
unsigned long lastSampleTime = 0;

uint8_t ringBuf[RING_BUF_SIZE][PACKET_SIZE];
uint16_t writeIdx = 0;
uint16_t sendIdx  = 0;
uint16_t buffered = 0;

class ServerCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer* server) override {
    deviceConnected = true;
    digitalWrite(LED_PIN, HIGH);
  }

  void onDisconnect(BLEServer* server) override {
    deviceConnected = false;
    wasConnected = true;
    digitalWrite(LED_PIN, LOW);
  }
};

void writeRegister(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission(true);
}

void initMPU6050() {
  writeRegister(MPU6050_REG_PWR_MGMT_1, 0x00);
  delay(100);

  writeRegister(MPU6050_REG_ACCEL_CONFIG, 0x10);

  writeRegister(MPU6050_REG_GYRO_CONFIG, 0x08);

  writeRegister(MPU6050_REG_SMPLRT_DIV, 19);

  writeRegister(MPU6050_REG_CONFIG, 0x03);
}

void readIMU(int16_t* accel, int16_t* gyro) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(MPU6050_REG_ACCEL_XOUT_H);
  Wire.endTransmission(false);
  Wire.requestFrom((uint8_t)MPU6050_ADDR, (uint8_t)14, (uint8_t)true);

  accel[0] = (Wire.read() << 8) | Wire.read();
  accel[1] = (Wire.read() << 8) | Wire.read();
  accel[2] = (Wire.read() << 8) | Wire.read();

  Wire.read();
  Wire.read();

  gyro[0] = (Wire.read() << 8) | Wire.read();
  gyro[1] = (Wire.read() << 8) | Wire.read();
  gyro[2] = (Wire.read() << 8) | Wire.read();
}

uint8_t readBatteryPercent() {
  int raw = analogRead(BATTERY_PIN);
  float voltage = raw * 2.0 * 3.3 / 4095.0;
  float percent = (voltage - 3.0) / (4.2 - 3.0) * 100.0;
  if (percent > 100.0) percent = 100.0;
  if (percent < 0.0) percent = 0.0;
  return (uint8_t)percent;
}

void buildPacket(uint8_t* packet, uint32_t timestamp, int16_t* accel, int16_t* gyro) {
  packet[0] = timestamp & 0xFF;
  packet[1] = (timestamp >> 8) & 0xFF;
  packet[2] = (timestamp >> 16) & 0xFF;
  packet[3] = (timestamp >> 24) & 0xFF;

  packet[4]  = accel[0] & 0xFF;
  packet[5]  = (accel[0] >> 8) & 0xFF;
  packet[6]  = accel[1] & 0xFF;
  packet[7]  = (accel[1] >> 8) & 0xFF;
  packet[8]  = accel[2] & 0xFF;
  packet[9]  = (accel[2] >> 8) & 0xFF;

  packet[10] = gyro[0] & 0xFF;
  packet[11] = (gyro[0] >> 8) & 0xFF;
  packet[12] = gyro[1] & 0xFF;
  packet[13] = (gyro[1] >> 8) & 0xFF;
  packet[14] = gyro[2] & 0xFF;
  packet[15] = (gyro[2] >> 8) & 0xFF;

  packet[16] = 0x00;
  packet[17] = 0x00;

  packet[18] = readBatteryPercent();

  packet[19] = packetSequence++;
}

void bufferPacket(uint32_t timestamp, int16_t* accel, int16_t* gyro) {
  buildPacket(ringBuf[writeIdx], timestamp, accel, gyro);
  writeIdx = (writeIdx + 1) % RING_BUF_SIZE;

  if (buffered < RING_BUF_SIZE) {
    buffered++;
  } else {
    sendIdx = (sendIdx + 1) % RING_BUF_SIZE;
  }
}

bool sendNextBuffered() {
  if (buffered == 0) return false;

  pCharacteristic->setValue(ringBuf[sendIdx], PACKET_SIZE);
  pCharacteristic->notify();

  sendIdx = (sendIdx + 1) % RING_BUF_SIZE;
  buffered--;
  return true;
}

void blinkReady() {
  for (int i = 0; i < 3; i++) {
    digitalWrite(LED_PIN, HIGH);
    delay(200);
    digitalWrite(LED_PIN, LOW);
    delay(200);
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  Wire.begin();
  Wire.setClock(400000);

  initMPU6050();
  Serial.println("MPU-6050 initialized");

  BLEDevice::init(DEVICE_NAME);
  pServer = BLEDevice::createServer();
  pServer->setCallbacks(new ServerCallbacks());

  BLEService* pService = pServer->createService(SERVICE_UUID);

  pCharacteristic = pService->createCharacteristic(
    CHARACTERISTIC_UUID,
    BLECharacteristic::PROPERTY_NOTIFY
  );

  pCharacteristic->addDescriptor(new BLE2902());

  pService->start();

  BLEAdvertising* pAdvertising = BLEDevice::getAdvertising();
  pAdvertising->addServiceUUID(SERVICE_UUID);
  pAdvertising->setScanResponse(true);
  pAdvertising->setMinPreferred(0x06);
  BLEDevice::startAdvertising();

  Serial.print("BLE advertising as: ");
  Serial.println(DEVICE_NAME);

  blinkReady();
}

void loop() {
  if (wasConnected && !deviceConnected) {
    delay(500);
    BLEDevice::startAdvertising();
    Serial.println("Disconnected - re-advertising");
    wasConnected = false;
  }

  unsigned long now = millis();
  if (now - lastSampleTime >= SAMPLE_INTERVAL_MS) {
    lastSampleTime = now;

    int16_t accel[3], gyro[3];
    readIMU(accel, gyro);

    bufferPacket((uint32_t)now, accel, gyro);
  }

  if (deviceConnected && buffered > 0) {
    for (int i = 0; i < FLUSH_BATCH_SIZE && buffered > 0; i++) {
      sendNextBuffered();
    }

    digitalWrite(LED_PIN, LOW);
  } else if (!deviceConnected) {
    static unsigned long lastBlink = 0;
    if (now - lastBlink >= 1000) {
      lastBlink = now;
      digitalWrite(LED_PIN, !digitalRead(LED_PIN));
    }
  }
}
