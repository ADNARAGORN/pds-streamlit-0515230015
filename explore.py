import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

df = pd.read_csv("data/shot_logs.csv")

print("=== 1) BOYUT (satır, sütun) ===")
print(df.shape)

print("\n=== 2) İLK 5 SATIR ===")
print(df.head())

print("\n=== 3) VERİ TİPLERİ ===")
print(df.dtypes)

print("\n=== 4) EKSİK DEĞER SAYILARI ===")
print(df.isna().sum())

print("\n=== 5) HEDEF DAĞILIMI ===")
print(df["SHOT_RESULT"].value_counts())
print(df["FGM"].value_counts())

print("\n=== 6) TUHAF DEĞER KONTROLÜ ===")
print(df[["TOUCH_TIME", "SHOT_DIST", "CLOSE_DEF_DIST", "SHOT_CLOCK", "DRIBBLES"]].describe())

print("\n=== 7) GAME_CLOCK örnekleri ===")
print(df["GAME_CLOCK"].head(10).tolist())

print("\n=== 8) GAME_CLOCK -> saniye ===")
df["GAME_CLOCK_SEC"] = df["GAME_CLOCK"].apply(lambda t: int(t.split(":")[0]) * 60 + int(t.split(":")[1]))
print(df[["GAME_CLOCK", "GAME_CLOCK_SEC"]].head())

print("\n=== 9) SHOT_CLOCK eksik olan şutlar ===")
eksik = df[df["SHOT_CLOCK"].isna()]
print("Eksik satır sayısı:", len(eksik))
print("Bunlardan oyun saatinde 24 sn veya daha az kalanlar:", (eksik["GAME_CLOCK_SEC"] <= 24).sum())

print("\n=== 10) TOUCH_TIME hatalı değerler ===")
print("Negatif olanlar:", (df["TOUCH_TIME"] < 0).sum())
print("Tam 0 olanlar:", (df["TOUCH_TIME"] == 0).sum())


print("Oyun saati 24 sn'den fazla olup yine de eksik olanlar:", (eksik["GAME_CLOCK_SEC"] > 24).sum())