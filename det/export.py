"""det/keep/best.pt -> bot/games/fnaf_enemies.onnx"""
import shutil
from ultralytics import YOLO
shutil.move(YOLO('det/keep/best.pt').export(format='onnx',imgsz=(320,512),opset=12,simplify=False),'bot/games/fnaf_enemies.onnx')
