import os
import pandas as pd
from sklearn.model_selection import train_test_split

# التأكد من وجود فولدر المخرجات
os.makedirs("02_prepare", exist_ok=True)

# ==========================================
# 1. تجهيز داتا موديل السعر (Model 1)
# ==========================================
print("Preparing Model 1 (Price Prediction) data...")
vehicles = pd.read_csv("data/vehicles.csv")

price_features = ["Vehicle_Type", "Year", "Booking_Count", "Month"]
price_target = "Price_Per_Day"

# اختيار الأعمدة المطلوبة فقط
price_df = vehicles[price_features + [price_target]].copy()

# تقسيم عشوائي 80% train / 20% test
price_train, price_test = train_test_split(
    price_df,
    test_size=0.2,
    random_state=42
)

price_train.to_csv("02_prepare/price_train.csv", index=False)
price_test.to_csv("02_prepare/price_test.csv", index=False)

print(f"  -> price_train.csv saved: {price_train.shape}")
print(f"  -> price_test.csv saved:  {price_test.shape}")

# ==========================================
# 2. تجهيز داتا موديل التوصية (Model 2)
# ==========================================
print("\nPreparing Model 2 (Recommendation) data...")
rec_path = "01_data/rec_pairs.csv"

if not os.path.exists(rec_path):
    print(f"  [!] الملف {rec_path} غير موجود بعد. شغّل الكود تاني لما خطوة 1 تخلص.")
else:
    rec = pd.read_csv(rec_path)

    # ترتيب زمني حسب الشهر (من الأقدم للأحدث)
    rec = rec.sort_values(by="Month", ascending=True, kind="mergesort").reset_index(drop=True)

    # التأكد من عدم وجود NaN في الأعمدة الأساسية (حماية إضافية للـ Cold Start)
    rec["User_Pref_Type"] = rec["User_Pref_Type"].fillna("Unknown")
    rec["User_Prior_Bookings"] = rec["User_Prior_Bookings"].fillna(0)
    rec["Type_Match"] = rec["Type_Match"].fillna(0)
    rec["Price_Ratio"] = rec["Price_Ratio"].fillna(1.0)

    # تقسيم زمني صارم بدون تداخل في نفس الشهر:
    # التدريب: شهور 1-9 | الاختبار: شهور 10-12
    rec_train = rec[rec["Month"] <= 9].copy()
    rec_test = rec[rec["Month"] >= 10].copy()

    rec_train.to_csv("02_prepare/rec_train.csv", index=False)
    rec_test.to_csv("02_prepare/rec_test.csv", index=False)

    print(f"  -> rec_train.csv saved: {rec_train.shape} (Months: {rec_train['Month'].min()} to {rec_train['Month'].max()})")
    print(f"  -> rec_test.csv saved:  {rec_test.shape} (Months: {rec_test['Month'].min()} to {rec_test['Month'].max()})")
    print("\nDone! All 4 files are ready in 02_prepare/")