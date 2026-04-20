# 🛡️ AI Phát hiện Email Spam / Phishing

## 📌 Tổng quan
Dự án sử dụng **Machine Learning (Naive Bayes + TF-IDF)** để phát hiện email spam/lừa đảo (phishing). Đây là sản phẩm demo cho **Chương 5 - Báo cáo giữa kỳ** môn Định hướng nghề nghiệp.

## 🧠 Công nghệ sử dụng
- **Python 3.x** - Ngôn ngữ chính
- **Scikit-learn** - Thư viện Machine Learning (Naive Bayes)
- **TF-IDF Vectorizer** - Chuyển văn bản thành vector số
- **Streamlit** - Xây dựng giao diện web

## 📊 Dataset
- 20 mẫu email tự tạo (10 spam/lừa đảo, 10 an toàn)
- Dữ liệu phục vụ mục đích học tập và demo

## 🚀 Cài đặt và Chạy

### Yêu cầu
- Python 3.7 trở lên

### Bước 1: Clone repository
```bash
git clone https://github.com/MinhNDB21/spam-detector.git
cd spam-detector
### Bước 2:Cài đặt thư viên
pip install -r requirements.txt
### Bước 3: Huấn luyện model
python train_model.py
### Bước 4: Chạy ứng dụng
streamlit run app.py
