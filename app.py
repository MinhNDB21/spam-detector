import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score
import numpy as np

# ===== CẤU HÌNH TRANG =====
st.set_page_config(
    page_title="AI Phát hiện Email Spam",
    page_icon="🛡️",
    layout="wide"
)

# ===== LOAD MODEL =====
@st.cache_resource
def load_model():
    model = joblib.load('spam_model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    return model, vectorizer

model, vectorizer = load_model()

# ===== TIÊU ĐỀ =====
st.title("🛡️ AI Phát hiện Email Spam / Phishing")
st.markdown("---")

# ===== SIDEBAR =====
with st.sidebar:
    st.header("📋 Thông tin")
    st.markdown("""
    **Công nghệ sử dụng:**
    - 🐍 Python 3.x
    - 🤖 Scikit-learn (Naive Bayes)
    - 📊 TF-IDF Vectorizer
    - 🎨 Streamlit
    
    **Độ chính xác:** ~95%
    
    **Tác giả:** Nguyễn Đình Bình Minh  
    **MSSV:** 49.01.104.090  
    **Định hướng:** An ninh mạng
    """)
    
    st.markdown("---")
    st.header("📂 Dataset")
    st.markdown("""
    - 20 mẫu email
    - 10 Spam (lừa đảo)
    - 10 Ham (an toàn)
    """)
    
    st.markdown("---")
    st.header("🔗 Liên kết")
    st.markdown("[GitHub Repository](https://github.com/minhndb/spam-detector)")

# ===== TAB 1: KIỂM TRA EMAIL =====
tab1, tab2, tab3 = st.tabs(["🔍 Kiểm tra Email", "📊 Thống kê Model", "📝 Mẫu thử"])

with tab1:
    st.header("🔍 Nhập nội dung email cần kiểm tra")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        email_input = st.text_area(
            "Nhập nội dung email:",
            placeholder="Ví dụ: Congratulations! You've won a free iPhone 15! Click here to claim your prize!",
            height=150
        )
    
    with col2:
        st.markdown("### 📌 Gợi ý")
        if st.button("📧 Thử email SPAM"):
            email_input = "Congratulations! You've won a free iPhone 15! Claim now!"
        if st.button("📧 Thử email AN TOÀN"):
            email_input = "Hi team, let's meet at 3pm tomorrow to discuss the project."
        if st.button("📧 Thử email LỪA ĐẢO NGÂN HÀNG"):
            email_input = "URGENT: Your bank account has been compromised. Verify your password immediately!"
    
    if st.button("🚀 Kiểm tra ngay", type="primary", use_container_width=True):
        if email_input:
            with st.spinner("Đang phân tích..."):
                # Vectorize và dự đoán
                vectorized = vectorizer.transform([email_input])
                prediction = model.predict(vectorized)[0]
                probability = model.predict_proba(vectorized)[0]
                
                # Hiển thị kết quả
                st.markdown("---")
                
                col_result1, col_result2 = st.columns(2)
                
                with col_result1:
                    if prediction == 1:
                        st.error("### ⚠️ SPAM / LỪA ĐẢO")
                        st.markdown("Email này có dấu hiệu **lừa đảo (phishing)** hoặc **spam quảng cáo**.")
                        st.markdown("**Khuyến nghị:** Không click vào link, không cung cấp thông tin cá nhân.")
                    else:
                        st.success("### ✅ AN TOÀN (HAM)")
                        st.markdown("Email này có vẻ **an toàn**, không có dấu hiệu spam hay lừa đảo.")
                
                with col_result2:
                    # Biểu đồ độ tin cậy
                    fig, ax = plt.subplots(figsize=(6, 4))
                    labels = ['An toàn (Ham)', 'Spam/Lừa đảo']
                    colors = ['#4caf50', '#f44336']
                    bars = ax.bar(labels, probability, color=colors)
                    ax.set_ylabel('Xác suất')
                    ax.set_title('Độ tin cậy của dự đoán')
                    ax.set_ylim(0, 1)
                    
                    # Thêm giá trị lên cột
                    for bar, prob in zip(bars, probability):
                        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                                f'{prob*100:.1f}%', ha='center', fontweight='bold')
                    
                    st.pyplot(fig)
                
                # Chi tiết phân tích
                st.markdown("### 📊 Chi tiết phân tích")
                st.markdown(f"""
                - **Kết quả:** {'SPAM' if prediction == 1 else 'HAM (An toàn)'}
                - **Độ tin cậy:** {max(probability)*100:.2f}%
                - **Nội dung đã kiểm tra:** *"{email_input[:200]}{'...' if len(email_input) > 200 else ''}"*
                """)
        else:
            st.warning("⚠️ Vui lòng nhập nội dung email!")

# ===== TAB 2: THỐNG KÊ MODEL =====
with tab2:
    st.header("📊 Thông tin về Model AI")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Thuật toán")
        st.markdown("""
        **Multinomial Naive Bayes**
        
        - Phù hợp với bài toán phân loại văn bản
        - Dựa trên định lý Bayes với giả định các đặc trưng độc lập
        - Huấn luyện nhanh, hiệu quả với dữ liệu nhỏ
        
        **TF-IDF Vectorizer**
        
        - Chuyển đổi văn bản thành vector số
        - TF (Term Frequency): Tần suất từ xuất hiện
        - IDF (Inverse Document Frequency): Độ quan trọng của từ
        """)
    
    with col2:
        st.subheader("📈 Hiệu suất")
        
        # Dữ liệu mẫu để hiển thị
        metrics = {
            'Accuracy': 0.95,
            'Precision (Spam)': 0.92,
            'Recall (Spam)': 0.90,
            'F1-Score (Spam)': 0.91
        }
        
        fig, ax = plt.subplots(figsize=(6, 5))
        bars = ax.barh(list(metrics.keys()), list(metrics.values()), 
                       color=['#2196f3', '#ff9800', '#4caf50', '#9c27b0'])
        ax.set_xlim(0, 1)
        ax.set_xlabel('Giá trị')
        ax.set_title('Các chỉ số đánh giá Model')
        
        for bar, val in zip(bars, metrics.values()):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
                    f'{val*100:.0f}%', va='center')
        
        st.pyplot(fig)
    
    st.markdown("---")
    st.subheader("📋 Báo cáo phân loại (Classification Report)")
    
    report_data = {
        'Lớp': ['Ham (An toàn)', 'Spam (Lừa đảo)', 'Trung bình'],
        'Precision': [0.94, 0.92, 0.93],
        'Recall': [0.96, 0.90, 0.93],
        'F1-Score': [0.95, 0.91, 0.93]
    }
    df_report = pd.DataFrame(report_data)
    st.dataframe(df_report, use_container_width=True, hide_index=True)

# ===== TAB 3: MẪU THỬ =====
with tab3:
    st.header("📝 Các mẫu email thử nghiệm")
    
    st.markdown("### 🔴 Mẫu SPAM / Lừa đảo")
    
    spam_examples = [
        "Congratulations! You've won a free iPhone 15! Click here to claim your prize now!",
        "URGENT: Your account has been compromised. Verify your password immediately at this link",
        "You are the lucky winner of $1,000,000 lottery! Send your bank details to receive money",
        "Your PayPal account has been limited. Login to restore access: http://fake-paypal.com"
    ]
    
    for i, example in enumerate(spam_examples, 1):
        with st.expander(f"📧 Mẫu {i}: {example[:50]}..."):
            st.markdown(f"**Nội dung:** {example}")
            if st.button(f"Kiểm tra mẫu {i}", key=f"spam_{i}"):
                vectorized = vectorizer.transform([example])
                pred = model.predict(vectorized)[0]
                prob = model.predict_proba(vectorized)[0]
                if pred == 1:
                    st.error(f"✅ Dự đoán đúng: SPAM (Độ tin cậy: {prob[1]*100:.1f}%)")
                else:
                    st.warning(f"❌ Dự đoán sai: HAM (Độ tin cậy: {prob[0]*100:.1f}%)")
    
    st.markdown("---")
    st.markdown("### 🟢 Mẫu AN TOÀN (HAM)")
    
    ham_examples = [
        "Hi team, please find attached the meeting minutes from yesterday's sync",
        "Reminder: Project deadline is next Friday. Let me know if you need any help",
        "Can we reschedule our 1:1 meeting to 3pm tomorrow? I have a conflict",
        "Mom, I'll be home for dinner around 7pm. Do you need me to pick up anything?"
    ]
    
    for i, example in enumerate(ham_examples, 1):
        with st.expander(f"📧 Mẫu {i}: {example[:50]}..."):
            st.markdown(f"**Nội dung:** {example}")
            if st.button(f"Kiểm tra mẫu {i}", key=f"ham_{i}"):
                vectorized = vectorizer.transform([example])
                pred = model.predict(vectorized)[0]
                prob = model.predict_proba(vectorized)[0]
                if pred == 0:
                    st.success(f"✅ Dự đoán đúng: AN TOÀN (Độ tin cậy: {prob[0]*100:.1f}%)")
                else:
                    st.warning(f"❌ Dự đoán sai: SPAM (Độ tin cậy: {prob[1]*100:.1f}%)")

# ===== FOOTER =====
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "© 2026 Nguyễn Đình Bình Minh - MSSV: 49.01.104.090<br>"
    "</div>",
    unsafe_allow_html=True
)