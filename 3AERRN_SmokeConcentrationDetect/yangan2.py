import minimalmodbus
import serial
import time
import csv
from datetime import datetime
import os


# ================= 1. 配置两个传感器 =================
def init_instrument(port):
    """初始化传感器通信参数"""
    instrument = minimalmodbus.Instrument(port=port, slaveaddress=1, mode=minimalmodbus.MODE_RTU)
    instrument.serial.baudrate = 9600  # 波特率
    instrument.serial.bytesize = 8  # 数据位
    instrument.serial.parity = serial.PARITY_NONE  # 校验位
    instrument.serial.stopbits = 1  # 停止位
    instrument.serial.timeout = 1.0  # 读超时（秒）
    # 保存端口名称到instrument对象便于后续调用
    instrument.port_name = port
    return instrument


# 初始化COM4和COM5传感器
instrument_com4 = init_instrument('COM4')
instrument_com5 = init_instrument('COM5')

# ================= 2. CSV 文件初始化 =================
csv_file_com4 = 'smoke_temp_humidity_com4.csv'
csv_file_com5 = 'smoke_temp_humidity_com5.csv'


# 初始化CSV表头（若文件不存在）
def init_csv(csv_file):
    if not os.path.exists(csv_file):
        with open(csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "Smoke(ppm)", "Temp(°C)", "Humidity(%)"])


init_csv(csv_file_com4)
init_csv(csv_file_com5)


# ================= 3. 数据读取与保存函数 =================
def read_and_save(instrument, csv_file):
    """读取单个传感器数据并保存到CSV"""
    try:
        # 读取寄存器数据
        raw_temp = instrument.read_register(registeraddress=1, functioncode=3, signed=False)
        raw_humidity = instrument.read_register(registeraddress=2, functioncode=3, signed=False)
        raw_smoke = instrument.read_register(registeraddress=11, functioncode=3, signed=False)

        # 数据转换
        temperature = (raw_temp - 2000) / 100.0
        humidity = raw_humidity / 100.0
        smoke_ppm = raw_smoke

        # 获取时间戳
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 写入CSV
        with open(csv_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, smoke_ppm, temperature, humidity])
            f.flush()

        # 返回格式化的输出信息（使用自定义的port_name属性）
        return f"{timestamp} | {instrument.port_name} | 烟雾: {smoke_ppm} ppm | 温度: {temperature:.2f} ℃ | 湿度: {humidity:.2f} %"

    except minimalmodbus.NoResponseError:
        return f"错误：{instrument.port_name} 传感器无响应，请检查接线与供电"
    except minimalmodbus.InvalidResponseError:
        return f"错误：{instrument.port_name} 收到无效响应，请校验通信参数"
    except Exception as e:
        return f"{instrument.port_name} 未知错误：{e}"


# ================= 4. 主循环 =================
print("开始实时读取COM4/COM5传感器：按 Ctrl+C 停止")
try:
    while True:
        # 读取COM4传感器数据
        print(read_and_save(instrument_com4, csv_file_com4))

        # 读取COM5传感器数据
        print(read_and_save(instrument_com5, csv_file_com5))

        # 分隔输出（可选）
        print("-" * 80)

        time.sleep(1)  # 每1秒读取一次

except KeyboardInterrupt:
    print("\n已停止读取。")