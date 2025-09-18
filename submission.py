# -------------------------------
# 1. Kütüphaneleri Yükle
# -------------------------------
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor # Yeni model için
from sklearn.model_selection import KFold # Daha hızlı CV için
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder # Kategorik veriler için

# -------------------------------
# 2. Veriyi Yükle
# -------------------------------
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample_submission = pd.read_csv("sample_submission.csv")

# -------------------------------
# 3. Gelişmiş Feature Engineering Fonksiyonu
# -------------------------------
def build_session_and_user_features(df, user_features=None, train_mode=True):
    """
    Hem seans hem de kullanıcı bazlı özellikleri oluşturan gelişmiş fonksiyon.
    train_mode=True ise kullanıcı özelliklerini oluşturur, False ise hazır kullanır.
    """
    # Seans bazlı özellikler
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
    
    # event toplamı
    features["event_count"] = features["view_count"] + features["add_cart_count"] + features["remove_cart_count"] + features["buy_count"]
    features["has_buy"] = (features["buy_count"] > 0).astype(int)
    features["buy_ratio"] = (features["buy_count"] / features["event_count"]).fillna(0)
    features["diversity_ratio"] = (features["unique_products"] / features["event_count"]).fillna(0)
    features["cart_balance"] = features["add_cart_count"] - features["remove_cart_count"]
    features["cart_to_view_ratio"] = (features["add_cart_count"] / features["view_count"]).replace([np.inf],0).fillna(0)

    # Zaman özellikleri
    df2 = df.copy()
    df2["event_time"] = pd.to_datetime(df2["event_time"])
    first_event_time = df2.groupby("user_session")["event_time"].min()
    features["start_hour"] = first_event_time.dt.hour
    features["start_day_of_week"] = first_event_time.dt.dayofweek
    features["is_weekend"] = features["start_day_of_week"].isin([5, 6]).astype(int)

    # Süre özellikleri
    span = df2.groupby("user_session")["event_time"].agg(["min", "max"])
    dur_min = (span["max"] - span["min"]).dt.total_seconds().clip(lower=0) / 60.0
    features["session_duration_min"] = dur_min.fillna(0)
    features["events_per_min"] = (features["event_count"] / (features["session_duration_min"] + 1e-6)).fillna(0)

    # Kullanıcı ID'sini ekle
    session_user_map = df2[["user_session", "user_id"]].drop_duplicates().set_index("user_session")
    features = features.join(session_user_map, how="left")

    # Kullanıcı bazlı özellikleri birleştir
    if train_mode:
        user_features = df.groupby("user_id").agg({
            "user_session": "nunique",
            "event_type": "count",
            "product_id": "nunique",
        }).rename(columns={
            "user_session": "user_total_sessions",
            "event_type": "user_total_events",
            "product_id": "user_unique_products"
        })
        features = features.merge(user_features, left_on="user_id", right_index=True, how="left")
        
        # User özelliklerini return et, test seti için lazım olacak
        return features.drop(columns=["user_id"]), user_features
    else:
        # Test seti için, eğitim setinde oluşturulan user_features'ı kullan
        features = features.merge(user_features, left_on="user_id", right_index=True, how="left")
        return features.drop(columns=["user_id"])

# -------------------------------
# 4. Train ve Test feature hazırlama (Geliştirilmiş)
# -------------------------------
# train_mode=True ile hem X_train_full hem de user_features_train'i oluşturalım
X_train_full, user_features_train = build_session_and_user_features(train, train_mode=True)

# test_mode=False ve user_features_train ile X_test'i oluşturalım
X_test = build_session_and_user_features(test, user_features=user_features_train, train_mode=False)

# Hedef değişkeni oluştur
y_train_full = train.groupby("user_session")["session_value"].mean()

# -------------------------------
# 5. Modeli Eğit ve Tahmin Et
# -------------------------------
# Daha hızlı bir model olan CatBoost'u kullanacağız.
cat_model = CatBoostRegressor(
    iterations=2000,
    learning_rate=0.05,
    depth=8,
    loss_function='RMSE',
    random_seed=42,
    verbose=0 # Son sunum dosyasında log çıktısı olmasın
)

# Modeli tüm eğitim verisi üzerinde eğit
cat_model.fit(X_train_full, y_train_full)

# Test seti üzerinde tahmin yap
y_test_pred = cat_model.predict(X_test)

# -------------------------------
# 6. Submission dosyası
# -------------------------------
submission = pd.DataFrame({
    "user_session": X_test.index,
    "session_value": y_test_pred
})
submission.to_csv("submission.csv", index=False)

print("submission.csv dosyası başarıyla oluşturuldu!")