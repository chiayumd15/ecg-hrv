constexpr uint8_t  PIN_ECG   = A0;
constexpr uint8_t  PIN_LO_P  = 10;
constexpr uint8_t  PIN_LO_N  = 11;
constexpr uint32_t SAMPLE_US = 2000;   // 1 000 000 / 500 Hz

void setup() {
  Serial.begin(115200);
  analogReadResolution(14);
  pinMode(PIN_LO_P, INPUT);
  pinMode(PIN_LO_N, INPUT);
  Serial.println("#ECG fs=500 bits=14");
}

void loop() {
  static uint32_t next = micros();

  if ((int32_t)(micros() - next) < 0) return;
  next += SAMPLE_US;

  int val = analogRead(PIN_ECG);
  uint8_t lo = digitalRead(PIN_LO_P) | digitalRead(PIN_LO_N);

  Serial.print(val);
  Serial.print(',');
  Serial.println(lo);
}
