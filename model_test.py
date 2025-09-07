import pickle
import pandas as pd

# Pipeline yükle
with open("diamond_pipeline.pkl", "rb") as f:
    pipeline = pickle.load(f)

# Test CSV oku
test_data = pd.read_csv("diamond_test.csv")

# Tahmin yap (artık string kategorileri handle edecek)
predictions = pipeline.predict(test_data)
print(predictions[:10])