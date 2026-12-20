from model import build_model

model, infos, metrics = build_model()
print("MAE :", metrics["mae"])
print("R²  :", metrics["r2"])
