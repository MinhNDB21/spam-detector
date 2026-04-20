import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

# 1. Tạo dữ liệu mẫu (email thật và spam)
data = {
    'text': [
        # SPAM (nhãn 1)
        "Congratulations! You've won a free iPhone 15! Click here to claim your prize now!",
        "URGENT: Your account has been compromised. Verify your password immediately at this link",
        "You are the lucky winner of $1,000,000 lottery! Send your bank details to receive money",
        "LIMITED TIME OFFER: Get 90% OFF on Rolex watches! Buy now before stock runs out!",
        "Your PayPal account has been limited. Login to restore access: http://fake-paypal.com",
        "Earn $5000 per week working from home! No experience required! Sign up now!",
        "Dear valued customer, your Amazon order #12345 is confirmed. Track your package here: http://bit.ly/fake",
        "Increase your followers by 10000 in 24 hours! Buy Instagram followers cheap!",
        "You have (1) new voicemail. Listen now: http://scam-voicemail.com",
        "CLAIM YOUR FREE GIFT CARD! Walmart $500 gift card waiting for you!",
        
        # HAM (Không spam - nhãn 0)
        "Hi team, please find attached the meeting minutes from yesterday's sync",
        "Reminder: Project deadline is next Friday. Let me know if you need any help",
        "Can we reschedule our 1:1 meeting to 3pm tomorrow? I have a conflict",
        "Thanks for your email. I'll review the document and get back to you by EOD",
        "The server maintenance is scheduled for Saturday 2am-4am EST",
        "Happy birthday! Hope you have a wonderful day filled with joy!",
        "Mom, I'll be home for dinner around 7pm. Do you need me to pick up anything?",
        "Here's the recipe for the chocolate cake we talked about: Ingredients: flour, sugar...",
        "The quarterly report is ready for your review. Let's discuss on Monday",
        "Just checking in to see how you're doing. Haven't heard from you in a while!"
    ],
    'label': [1,1,1,1,1,1,1,1,1,1] + [0,0,0,0,0,0,0,0,0,0]  # 10 spam, 10 ham
}

df = pd.DataFrame(data)
print(f"Dataset size: {len(df)} emails")
print(f"Spam: {sum(df['label'])} | Ham: {len(df) - sum(df['label'])}")

# 2. Chuyển đổi text thành vector số (TF-IDF)
vectorizer = TfidfVectorizer(stop_words='english', max_features=100)
X = vectorizer.fit_transform(df['text'])
y = df['label']

# 3. Chia dữ liệu train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 4. Huấn luyện model Naive Bayes
model = MultinomialNB()
model.fit(X_train, y_train)

# 5. Đánh giá model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n=== Model Accuracy: {accuracy*100:.2f}% ===")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

# 6. Lưu model
joblib.dump(model, 'spam_model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')
print("\n✅ Model saved: spam_model.pkl, vectorizer.pkl")

# 7. Test thử
test_emails = [
    "Congratulations! You won a lottery!",
    "Meeting at 3pm tomorrow"
]
for email in test_emails:
    vec = vectorizer.transform([email])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    print(f"\nEmail: '{email}'")
    print(f"Result: {'SPAM' if pred==1 else 'HAM'} (Confidence: {max(proba)*100:.1f}%)")