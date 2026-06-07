import joblib
import pandas as pd
import time
import random

def run_realtime_demo():
    print("--- Đang tải mô hình Machine Learning đã được tối ưu ---")
    try:
        model = joblib.load('battery_model.pkl')
        print("-> Tải mô hình thành công!\n")
    except FileNotFoundError:
        print("Lỗi: Không tìm thấy file 'battery_model.pkl'. Hãy chạy file 'train.py' trước!")
        return

    print("==================================================================")
    print("  HỆ THỐNG GIẢ LẬP THEO DÕI & DỰ ĐOÁN THỜI GIAN SẠC PIN ROBOT REAL-TIME")
    print("==================================================================")
    print("Đang kết nối với mạch quản lý pin (BMS) của Robot...\n")
    time.sleep(1)

    # Giả lập robot bắt đầu cắm sạc từ mức pin thấp 12%
    current_soc = 12.0
    current_temp = 29.5
    max_current = 2.0

    try:
        while current_soc <= 100.0:
            # Mô phỏng sự thay đổi vật lý của dòng và áp theo nguyên lý sạc CC-CV
            if current_soc < 80:
                voltage = 11.0 + (current_soc - 12) * 0.022
                current = max_current + random.uniform(-0.02, 0.02)
                current_temp += random.uniform(0.15, 0.3)  # Pin nóng dần lên
            else:
                voltage = 12.6
                current = max(0.08, max_current * (100 - current_soc) / 20.0)
                current_temp -= random.uniform(0.05, 0.15)  # Pin nguội dần khi dòng giảm

            # TỰ ĐỘNG TÍNH TOÁN CÔNG SUẤT ĐỂ ĐƯA VÀO MODEL NHƯ FILE TRAIN
            power = voltage * current

            # Tạo DataFrame với đúng 5 thuộc tính mà mô hình yêu cầu
            input_data = pd.DataFrame([{
                'battery_level': round(current_soc, 1),
                'voltage': round(voltage, 2),
                'current': round(current, 2),
                'temperature': round(current_temp, 1),
                'power': round(power, 2)  # Thuộc tính mới bổ sung
            }])

            # Sử dụng mô hình ML để dự đoán thời gian sạc còn lại
            predicted_rce = model.predict(input_data)[0]

            # In kết quả trực quan ra màn hình terminal
            print(f"[ROBOT STATUS] Pin: {current_soc:5.1f}% | Áp: {voltage:.2f}V | Dòng: {current:.2f}A | Công suất: {power:5.2f}W | Nhiệt độ: {current_temp:.1f}°C "
                  f"==> DỰ ĐOÁN: SẠC ĐẦY SAU {predicted_rce:5.1f} PHÚT")

            if current_soc >= 100:
                print("\n[HỆ THỐNG] -> Pin đã được sạc đầy 100%! Tự động ngắt dòng sạc để bảo vệ an toàn cho robot.")
                break
                
            current_soc += 2.0  # Tiến trình nhảy số nhanh 
            time.sleep(0.8)

    except KeyboardInterrupt:
        print("\nĐã dừng hệ thống giám sát giả lập.")

if __name__ == "__main__":
    run_realtime_demo()