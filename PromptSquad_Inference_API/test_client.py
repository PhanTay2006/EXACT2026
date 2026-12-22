import requests
import json

# URL API của bạn (thay thế cổng 8080 nếu cần)
# Nếu bạn chạy file này ngay trên Lightning.ai terminal, hãy dùng localhost:8080
# Nếu chạy trên máy tính cá nhân, hãy thay bằng link https://8080-xxxxx...
URL = "http://localhost:8080/predict"

def test_type1():
    print("========== ĐANG TEST BÀI TOÁN LOGIC (TYPE 1) ==========")
    payload = {
        "query_id": "T1_0001",
        "type": "type1",
        "query": "Is Student A eligible for graduation?",
        "premises": [
            "A student who has completed at least 120 credits is eligible for graduation.",
            "Student A has completed 118 credits."
        ],
        "options": ["Yes", "No", "Uncertain"]
    }
    
    try:
        response = requests.post(URL, json=payload)
        print("Mã trạng thái:", response.status_code)
        print("Kết quả trả về:")
        print(json.dumps(response.json(), indent=2, ensure_ascii=False))
    except Exception as e:
        print("Lỗi kết nối:", e)

def test_type2():
    print("\n========== ĐANG TEST BÀI TOÁN VẬT LÝ (TYPE 2) ==========")
    payload = {
        "query_id": "T2_0001",
        "type": "type2",
        "query": "Two resistors R1 = 4 ohm and R2 = 6 ohm are in parallel across a 12V battery. Find the total current.",
        "premises": [],
        "options": []
    }
    
    try:
        response = requests.post(URL, json=payload)
        print("Mã trạng thái:", response.status_code)
        print("Kết quả trả về:")
        print(json.dumps(response.json(), indent=2, ensure_ascii=False))
    except Exception as e:
        print("Lỗi kết nối:", e)

if __name__ == "__main__":
    test_type1()
    test_type2()
