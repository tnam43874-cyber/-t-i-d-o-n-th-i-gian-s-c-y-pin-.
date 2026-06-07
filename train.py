import pandas as pd
import numpy as np
import random
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# 1. Đọc dữ liệu từ file CSV gốc (lấy các mốc vật lý cơ bản)
try:
    df_base = pd.read_csv('battery_charging_data.csv')
except FileNotFoundError:
    print("Lỗi: Không tìm thấy file 'battery_charging_data.csv'. Vui lòng tạo file trước!")
    exit()

# ==============================================================================
# 2. TẠO DATASET TĂNG CƯỜNG (3,000 DÒNG MÔ PHỎNG ĐA KỊCH BẢN THỰC TẾ)
# ==============================================================================
np.random.seed(42)
random.seed(42)
records = []

# Giả lập 150 chu kỳ sạc khác nhau để mô hình học được nhiều trường hợp
for cycle in range(150):
    # Ngẫu nhiên chọn mức pin ban đầu của robot khi quay về trạm sạc (từ 5% đến 45%)
    start_soc = random.randint(5, 45)
    current_soc = start_soc
    
    # Ngẫu nhiên chọn kịch bản nhiệt độ môi trường (Mát, Bình thường, Nóng)
    env_type = random.choice(['cool', 'normal', 'hot'])
    if env_type == 'cool':
        temp = random.uniform(24.0, 27.0)
        max_current = 2.2  # Sạc nhanh hơn một chút vì mát
    elif env_type == 'normal':
        temp = random.uniform(28.0, 31.0)
        max_current = 2.0
    else:
        temp = random.uniform(34.0, 37.0)
        max_current = 1.5  # BMS chủ động giảm dòng sạc đầu vào để bảo vệ pin do quá nhiệt

    # Tính tổng thời gian sạc ước tính dựa trên kịch bản (để làm nhãn chuẩn)
    total_charging_time = (100 - start_soc) * (1.15 if env_type == 'hot' else 0.85)
    time_elapsed = 0
    
    while current_soc <= 100.0:
        # 2.1 Mô phỏng Điện áp (Voltage) tăng dần phi tuyến
        voltage = 10.8 + (current_soc / 100.0) * 1.8 + np.random.normal(0, 0.01)
        if voltage > 12.6: voltage = 12.6
        
        # 2.2 Mô phỏng Dòng điện (Current) theo nguyên lý CC-CV kết hợp Tác động Nhiệt độ
        if current_soc < 80:
            current = max_current + np.random.normal(0, 0.02)
            # Pin nóng lên nhanh ở giai đoạn sạc dòng cao
            temp += random.uniform(0.1, 0.25) if env_type != 'hot' else random.uniform(0.1, 0.35)
        else:
            # Giai đoạn CV: Pin đạt >80%, dòng giảm dần về sát 0
            current = max(0.05, max_current * (100 - current_soc) / 20.0) + np.random.normal(0, 0.01)
            # Pin bắt đầu nguội dần đi khi dòng sạc giảm
            temp -= random.uniform(0.05, 0.15)
            
        # Giới hạn nhiệt độ an toàn vật lý của pin
        temp = min(temp, 49.0) 
        temp = max(temp, 20.0)
        
        # 2.3 Tính thời gian còn lại thực tế (Target - rce)
        rce = max(0.0, total_charging_time - time_elapsed)
        
        # Lưu dòng dữ liệu thô
        records.append({
            'battery_level': round(current_soc, 1),
            'voltage': round(voltage, 2),
            'current': round(current, 2),
            'temperature': round(temp, 1),
            'rce': round(rce, 1)
        })
        
        if current_soc >= 100.0:
            break
            
        # Tiến trình sạc tăng dần theo thời gian
        current_soc += random.uniform(1.2, 2.5)
        time_elapsed += 2  # Mỗi bước tương đương 2 phút sạc thực tế

# Chuyển mảng thành DataFrame
df_large = pd.DataFrame(records)
print(f"-> Đã khởi tạo thành công Dataset mở rộng với: {len(df_large)} mẫu dữ liệu!")

# ==============================================================================
# 3. KỸ THUẬT FEATURE ENGINEERING (TẠO THUỘC TÍNH MỚI)
# ==============================================================================
# Tự động tạo thêm thuộc tính Công suất sạc (Power = V * I)
df_large['power'] = df_large['voltage'] * df_large['current']

# 4. Phân tách thuộc tính (X) và Nhãn (y) - Bổ sung thêm cột 'power' vào X
X = df_large[['battery_level', 'voltage', 'current', 'temperature', 'power']]
y = df_large['rce']

# Chia tập dữ liệu thành Train (80%) và Test (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Huấn luyện mô hình Random Forest Regressor nâng cao
print("\n--- Đang huấn luyện mô hình Random Forest với dữ liệu tối ưu ---")
model = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42)
model.fit(X_train, y_train)

# 6. Dự đoán và đánh giá mô hình
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n=== KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH SAU KHI THÊM DỮ LIỆU ===")
print(f"Sai số tuyệt đối trung bình (MAE): {mae:.4f} phút")
print(f"Độ chính xác R-squared (R2 Score): {r2:.4f} ({r2*100:.2f}%)")

# 7. Lưu mô hình mới
joblib.dump(model, 'battery_model.pkl')
print("\n-> Đã cập nhật và lưu mô hình mới vào file 'battery_model.pkl'")