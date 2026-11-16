# scripts/save_levels_config.py
import json
from pathlib import Path

ROOT = Path("D:/Yolo/Vision-AI")
out = ROOT / "configs" / "weather_levels.json"
out.parent.mkdir(parents=True, exist_ok=True)

cfg = {
    "library": "albumentations==2.0.8",
    "fog": {
        "1": {"alpha_coef": 0.05, "fog_coef_range": [0.20, 0.30]},
        "2": {"alpha_coef": 0.06, "fog_coef_range": [0.30, 0.45]},
        "3": {"alpha_coef": 0.08, "fog_coef_range": [0.45, 0.60]},
        "4": {"alpha_coef": 0.10, "fog_coef_range": [0.60, 0.75]},
        "5": {"alpha_coef": 0.12, "fog_coef_range": [0.75, 0.90]}},
    "rain": {
        "1": {"slant_range": [-5,5],  "drop_length": 10, "drop_width": 1, "blur_value": 3, "brightness_coefficient": 0.85, "rain_type": "drizzle"},
        "2": {"slant_range": [-8,8],  "drop_length": 14, "drop_width": 1, "blur_value": 4, "brightness_coefficient": 0.75, "rain_type": "default"},
        "3": {"slant_range": [-10,10],"drop_length": 18, "drop_width": 2, "blur_value": 5, "brightness_coefficient": 0.70, "rain_type": "default"},
        "4": {"slant_range": [-12,12],"drop_length": 22, "drop_width": 2, "blur_value": 6, "brightness_coefficient": 0.60, "rain_type": "heavy"},
        "5": {"slant_range": [-15,15],"drop_length": 26, "drop_width": 3, "blur_value": 7, "brightness_coefficient": 0.50, "rain_type": "torrential"}},
    "snow": {
        "1": {"snow_point_range": [0.05, 0.15], "brightness_coeff": 1.5, "method": "bleach"},
        "2": {"snow_point_range": [0.15, 0.25], "brightness_coeff": 1.8, "method": "bleach"},
        "3": {"snow_point_range": [0.25, 0.35], "brightness_coeff": 2.1, "method": "bleach"},
        "4": {"snow_point_range": [0.35, 0.45], "brightness_coeff": 2.4, "method": "bleach"},
        "5": {"snow_point_range": [0.45, 0.55], "brightness_coeff": 2.8, "method": "bleach"}},
    "training_config_L3_note": "При обучении применялись фактические значения из аудита: RandomFog(alpha_coef=0.08, fog_coef_range=(0.3,1.0)), RandomRain(drop_length=16, drop_width=2, blur_value=5, brightness_coefficient=0.7, rain_type='default', slant_range=(-10,10)), RandomSnow(brightness_coeff=2.1, snow_point_range=(0.1,0.3), method='bleach'). RandomSnow — HLS-осветление, не физическая модель снега."
}
out.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"✅ {out}")