import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import KFold # GroupKFold yerine geçici olarak KFold kullanıyoruz
from sklearn.metrics import mean_squared_error
import gc

# =============================================================================
# ADIM 1: VERİ YÜKLEME
# =============================================================================
try:
    train_df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')
    sample_submission_df = pd.read_csv('sample_submission.csv')
except FileNotFoundError:
    print("Dosyalar bulunamadı.")
    exit()
print("Veri setleri başarıyla yüklendi.")

# =============================================================================
# ADIM 2: ÖZELLİK MÜHENDİSLİĞİ (RECENCY ÖZELLİKLERİ EKLENDİ)
# =============================================================================
test_df['session_value'] = np.nan
full_df = pd.concat([train_df, test_df], ignore_index=True)
full_df['event_time'] = pd.to_datetime(full_df['event_time'], errors='coerce')

# --- YENİ: RECENCY ÖZELLİĞİ İÇİN VERİYİ SIRALAMA ---
print("Recency özellikleri için veri sıralanıyor...")
full_df.sort_values(['user_id', 'event_time'], inplace=True)

# --- YENİ: BİR ÖNCEKİ OLAYDAN BERİ GEÇEN SÜRE ---
# Her kullanıcının olayları arasında ne kadar süre geçtiğini saniye cinsinden hesaplayalım
full_df['time_since_last_event_seconds'] = full_df.groupby('user_id')['event_time'].diff().dt.total_seconds()


# --- TEMEL SEANS ÖZELLİKLERİ (AGGREGATION GÜNCELLENDİ) ---
event_type_pivot = pd.crosstab(full_df['user_session'], full_df['event_type'])
event_type_pivot.columns = [f'event_type_{col}_count' for col in event_type_pivot.columns]

# Aggregation (özetleme) işlemine yeni Recency özelliklerimizi ekleyelim
session_df = full_df.groupby('user_session').agg(
    event_count=('event_time', 'count'),
    unique_products=('product_id', 'nunique'),
    session_duration_seconds=('time_since_last_event_seconds', 'sum'), # Seans süresini bu yeni özellikten de hesaplayabiliriz
    
    # YENİ EKLENEN RECENCY ÖZELLİKLERİ
    mean_time_between_events=('time_since_last_event_seconds', 'mean'),
    max_time_between_events=('time_since_last_event_seconds', 'max'),
    std_time_between_events=('time_since_last_event_seconds', 'std')
)
session_df = session_df.join(event_type_pivot)

# --- ORAN ÖZELLİKLERİ ---
try:
    session_df['cart_to_view_ratio'] = session_df['event_type_ADD_CART_count'] / (session_df['event_type_VIEW_count'] + 1e-6)
    session_df['purchase_to_cart_ratio'] = session_df['event_type_BUY_count'] / (session_df['event_type_ADD_CART_count'] + 1e-6)
    session_df['purchase_to_view_ratio'] = session_df['event_type_BUY_count'] / (session_df['event_type_VIEW_count'] + 1e-6)
except KeyError:
    print("Oran özellikleri için sütunlar bulunamadı, bu adım atlanıyor.")

session_df.fillna(0, inplace=True)

session_value_map = train_df.drop_duplicates('user_session').set_index('user_session')['session_value']
session_df['session_value'] = session_df.index.map(session_value_map)

print("Tüm özellik mühendisliği adımları tamamlandı.")
del train_df, test_df, full_df, event_type_pivot
gc.collect()

# =============================================================================
# ADIM 3: MODEL EĞİTİMİ (DENEY VERSİYONU)
# =============================================================================
train_final = session_df[session_df['session_value'].notna()].copy()
test_final = session_df[session_df['session_value'].isna()].copy()

y = train_final['session_value']
X = train_final.drop(columns=['session_value'])
X_test = test_final.drop(columns=['session_value'])

NFOLDS = 5
folds = KFold(n_splits=NFOLDS, shuffle=True, random_state=42) # GroupKFold yerine KFold
sub_preds = np.zeros(X_test.shape[0])
oof_preds_mse = []

print("\nModel eğitim süreci (KFold, Orijinal-Target ile) başlıyor...")
for n_fold, (train_idx, valid_idx) in enumerate(folds.split(X, y)): # groups parametresi kaldırıldı
    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_valid, y_valid = X.iloc[valid_idx], y.iloc[valid_idx]

    lgb_params = {
        'objective': 'regression_l1',
        'metric': 'rmse',
        'n_estimators': 5000,
        'learning_rate': 0.01,
        'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 1,
        'lambda_l1': 1.0, 'lambda_l2': 1.0,
        'num_leaves': 31,
        'verbose': -1, 'n_jobs': -1, 'seed': 42 + n_fold,
    }
    model = lgb.LGBMRegressor(**lgb_params)
    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], eval_metric='rmse',
              callbacks=[lgb.early_stopping(200, verbose=False)])
              
    fold_preds = model.predict(X_test)
    sub_preds += fold_preds / folds.n_splits
    
    valid_preds = model.predict(X_valid)
    fold_mse = mean_squared_error(y_valid, valid_preds)
    oof_preds_mse.append(fold_mse)
    print(f"Fold {n_fold + 1} Gerçek RMSE: {np.sqrt(fold_mse):.4f}")
    
    del model, X_train, y_train, X_valid, y_valid
    gc.collect()

print(f"\nOrtalama CV Gerçek RMSE: {np.sqrt(np.mean(oof_preds_mse)):.4f}")

# =============================================================================
# ADIM 4: GÖNDERİM DOSYASI OLUŞTURMA
# =============================================================================
final_predictions = sub_preds
final_predictions[final_predictions < 0] = 0

submission = pd.read_csv('sample_submission.csv')
prediction_map = dict(zip(X_test.index, final_predictions))
submission['session_value'] = submission['user_session'].map(prediction_map)
submission['session_value'] = submission['session_value'].fillna(0)
submission.to_csv('submission.csv', index=False)

print("\n'submission.csv' dosyası başarıyla ve GÜVENLİ formatta oluşturuldu!")