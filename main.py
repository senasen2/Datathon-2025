# 1. Kütüphaneleri hazırlamak
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from catboost import CatBoostRegressor # CatBoost modeli için
from sklearn.preprocessing import LabelEncoder
import seaborn as sns # Görselleştirmeler için

# 2. Veriyi içeri almak
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

# 3. İlk bakış ve temel veri temizliği
print("Train seti ilk 5 satır:")
print(train_df.head())
print("\nTest seti ilk 5 satır:")
print(test_df.head())

print("\nTrain veri seti bilgisi:")
print(train_df.info())

# Tarih formatını düzenleme ve temizlik
train_df["event_time"] = pd.to_datetime(train_df["event_time"], errors="coerce")
train_df = train_df.drop_duplicates()
print("Tekrar eden satır sayısı (silme sonrası):", train_df.duplicated().sum())
print("Temizledikten sonra satır sayısı:", len(train_df))

# 4. Gelişmiş Özellik Mühendisliği Fonksiyonu
def build_features(df):
    # Sayım ve temel özellikler
    counts = df.groupby(["user_session", "event_type"])["product_id"].count().unstack().fillna(0)
    for col in ["VIEW", "ADD_CART", "REMOVE_CART", "BUY"]:
        if col not in counts.columns:
            counts[col] = 0
    counts = counts.rename(columns={
        "VIEW": "view_count",
        "ADD_CART": "add_cart_count",
        "REMOVE_CART": "remove_cart_count",
        "BUY": "buy_count"
    })
    
    basic = df.groupby("user_session").agg(
        unique_products=("product_id", "nunique"),
        unique_categories=("category_id", "nunique")
    )
    features = counts.join(basic, how="left")
    
    # Yeni özellikler
    features["event_count"] = features["view_count"] + features["add_cart_count"] + features["remove_cart_count"] + features["buy_count"]
    features["has_buy"] = (features["buy_count"] > 0).astype(int)
    features["buy_ratio"] = (features["buy_count"] / features["event_count"]).fillna(0)
    features["diversity_ratio"] = (features["unique_products"] / features["event_count"]).fillna(0)
    features["cart_balance"] = features["add_cart_count"] - features["remove_cart_count"]
    features["cart_to_view_ratio"] = (features["add_cart_count"] / features["view_count"]).replace([np.inf], 0).fillna(0)

    # Zaman ve Süre özellikleri
    df2 = df.copy()
    df2["event_time"] = pd.to_datetime(df2["event_time"])
    first_event_time = df2.groupby("user_session")["event_time"].min()
    features["start_hour"] = first_event_time.dt.hour
    features["start_day_of_week"] = first_event_time.dt.dayofweek
    features["is_weekend"] = features["start_day_of_week"].isin([5, 6]).astype(int)

    span = df2.groupby("user_session")["event_time"].agg(["min", "max"])
    dur_min = (span["max"] - span["min"]).dt.total_seconds().clip(lower=0) / 60.0
    features["session_duration_min"] = dur_min.fillna(0)
    features["events_per_min"] = (features["event_count"] / (features["session_duration_min"] + 1e-6)).fillna(0)

    # Kullanıcı ID'sini ekle
    session_user_map = df2[["user_session", "user_id"]].drop_duplicates().set_index("user_session")
    features = features.join(session_user_map, how="left")

    return features.fillna(0)

# 5. Veri Setlerini Oluşturma
# Eğitim verisi için özellikleri çıkar
X = build_features(train_df)
y = train_df.groupby("user_session")["session_value"].mean().loc[X.index]

# Kullanıcı bazlı özellikler (Geliştirilmiş)
user_features = train_df.groupby("user_id").agg(
    user_total_sessions=("user_session", "nunique"),
    user_total_events=("event_type", "count"),
    user_unique_products=("product_id", "nunique"),
    user_total_value=("session_value", "sum"),
    user_avg_value=("session_value", "mean")
)

# Segmentasyon
user_features["segment"] = pd.qcut(user_features["user_total_value"], q=3, labels=["Low", "Medium", "High"])

# Kullanıcı özelliklerini seans özelliklerine ekle
X = X.merge(user_features, left_on="user_id", right_index=True, how="left")

# 6. Modelleri Hazırlama ve Eğitim
# ... (geri kalan kodlar)

# 6. Modelleri Hazırlama ve Eğitim
# Modeller için uygun olmayan kolonları belirle
columns_to_drop = ["user_session", "user_id", "segment", "user_total_value", "user_avg_value"]
X_cleaned = X.drop(columns=columns_to_drop, errors='ignore')

# Veriyi bölme
X_train, X_valid, y_train, y_valid = train_test_split(
    X_cleaned, y, test_size=0.2, random_state=42
)

# Model 1: Linear Regression
lin = LinearRegression()
lin.fit(X_train, y_train)
pred_lin = lin.predict(X_valid)
mse_lin = mean_squared_error(y_valid, pred_lin)
print(f"LinearRegression MSE: {mse_lin:.2f}")

# Model 2: Random Forest
rf = RandomForestRegressor(
    n_estimators=300, max_depth=None, min_samples_leaf=2, random_state=42, n_jobs=-1
)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_valid)
mse_rf = mean_squared_error(y_valid, pred_rf)
print(f"RandomForestRegressor MSE: {mse_rf:.2f}")

# Model 3: CatBoost Regressor
cat = CatBoostRegressor(
    iterations=2000, 
    learning_rate=0.05, 
    depth=8, 
    loss_function='RMSE', 
    random_seed=42, 
    verbose=100
)
cat.fit(X_train, y_train, early_stopping_rounds=50)
pred_cat = cat.predict(X_valid)
mse_cat = mean_squared_error(y_valid, pred_cat)
print(f"CatBoostRegressor MSE: {mse_cat:.2f}")

# 7. Model Karşılaştırma Grafiği
mse_scores = [mse_lin, mse_rf, mse_cat]
models = ["Linear Reg.", "Random Forest", "CatBoost"]
plt.figure(figsize=(8, 5))
plt.bar(models, mse_scores, color=['skyblue', 'salmon', 'lightgreen'])
plt.title("Modellerin MSE Performansı")
plt.ylabel("MSE (Ortalama Kare Hata)")
plt.show()

# 8. Feature Importance (CatBoost için)
feature_importances = cat.get_feature_importance()
sorted_idx = np.argsort(feature_importances)[::-1]
features = X_cleaned.columns
plt.figure(figsize=(12, 7))
sns.barplot(x=feature_importances[sorted_idx], y=features[sorted_idx])
plt.title("CatBoost Özellik Önemleri")
plt.tight_layout()
plt.show()

print("\nVeri analizi ve modelleme adımları tamamlandı. En iyi modeli kullanarak submission.py dosyasını hazırlamaya geçebilirsiniz.")