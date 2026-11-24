import json
import pandas as pd

with open("model/scaler.json", encoding="utf-8") as f:
    scaler = json.load(f)

df = pd.read_csv("model/test_points.csv")
for col, mean, scale in zip(scaler["input_names"], scaler["x_mean"], scaler["x_scale"]):
    df[col] = (df[col] - mean) / scale

df[scaler["input_names"]].to_csv("model/test_points_norm.csv", index=False)

y_std_str = ",".join(str(x) for x in scaler["y_scale"])
print("Запускайте:")
print(f"python make_ip.py --model model/model.keras --points model/test_points_norm.csv --y-std {y_std_str}")