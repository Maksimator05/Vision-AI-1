import inspect
import albumentations as A
import cv2, numpy, pandas
import ultralytics
import torch, sys

print("Python:", sys.version.split()[0])
print("albumentations:", A.__version__)
print("ultralytics:", ultralytics.__version__)
print("torch:", torch.__version__)
print("opencv:", cv2.__version__)
print("numpy:", numpy.__version__)
print("pandas:", pandas.__version__)
print("="*70)

for cls in [A.RandomFog, A.RandomRain, A.RandomSnow]:
    print(f"\n{cls.__name__} signature:")
    print("  ", inspect.signature(cls.__init__))

print("\n" + "="*70)
print("ФАКТИЧЕСКИЕ параметры, применённые при обучении (level 3):")

# Те же kwargs, что были в create_augmented_datasets.py
fog = A.RandomFog(p=1.0, fog_lower=0.4, fog_upper=0.5)
rain = A.RandomRain(p=1.0, drop_length=16, drop_width=2, blur_value=5, brightness_coeff=0.7)
snow = A.RandomSnow(p=1.0, snow_point_lower=0.3, snow_point_upper=0.4, brightness_coeff=2.1)

for t in [fog, rain, snow]:
    print("  ", repr(t))