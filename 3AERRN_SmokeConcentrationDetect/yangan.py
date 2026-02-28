import minimalmodbus
import serial
import time
import csv
from datetime import datetime
import os

# ================= 1. 配置传感器 =================
# 根据实际 COM 口号修改 port 和 slaveaddress
instrument = minimalmodbus.Instrument(port='COM3', slaveaddress=1, mode=minimalmodbus.MODE_RTU)
instrument.serial.baudrate = 9600       # 波特率
instrument.serial.bytesize = 8          # 数据位
instrument.serial.parity   = serial.PARITY_NONE  # 校验位
instrument.serial.stopbits = 1          # 停止位
instrument.serial.timeout  = 1.0        # 读超时（秒）

# ================= 2. CSV 文件初始化 =================
csv_file = 'smoke_temp_humidity.csv'
if not os.path.exists(csv_file):
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp", "Smoke(ppm)", "Temp(°C)", "Humidity(%)"])

# ================= 3. 主循环 =================
print("开始实时读取：按 Ctrl+C 停止")
try:
    while True:
        try:
            # 原始寄存器读取（均为无符号整数）
            raw_temp     = instrument.read_register(registeraddress=1, functioncode=3, signed=False)   # 温度寄存器01H :contentReference[oaicite:0]{index=0}
            raw_humidity = instrument.read_register(registeraddress=2, functioncode=3, signed=False)   # 湿度寄存器02H :contentReference[oaicite:1]{index=1}
            raw_smoke    = instrument.read_register(registeraddress=11, functioncode=3, signed=False)  # 烟雾寄存器0BH :contentReference[oaicite:2]{index=2}

            # 数据转换
            temperature = (raw_temp - 2000) / 100.0    # 温度=(寄存器值-2000)/100 :contentReference[oaicite:3]{index=3}
            humidity    = raw_humidity / 100.0         # 湿度=寄存器值/100 :contentReference[oaicite:4]{index=4}
            smoke_ppm   = raw_smoke                    # 烟雾浓度直接即 ppm :contentReference[oaicite:5]{index=5}

            # 时间戳
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            # 写入 CSV
            with open(csv_file, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([timestamp, smoke_ppm, temperature, humidity])
                f.flush()

            # 控制台输出
            print(f"{timestamp} | 烟雾: {smoke_ppm} ppm | 温度: {temperature:.2f} ℃ | 湿度: {humidity:.2f} %")

        except minimalmodbus.NoResponseError:
            print("错误：传感器无响应，请检查接线与供电")
        except minimalmodbus.InvalidResponseError:
            print("错误：收到无效响应，请校验通信参数")
        except Exception as e:
            print(f"未知错误：{e}")

        time.sleep(1)  # 每 1 秒读取一次

except KeyboardInterrupt:
    print("\n已停止读取。")
