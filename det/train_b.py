"""Второе обучение на расширенном наборе, с весов первого обучения (24-я эпоха)."""
import os
from ultralytics import YOLO,settings
settings.update({'sync':False})
if __name__=='__main__':
    YOLO('det/cmp/best.pt').train(data='det/set.yaml',epochs=22,imgsz=512,batch=16,freeze=10,device='cpu',workers=2,cache='ram',
        project=os.path.abspath('det/fit'),name='b',exist_ok=True,plots=False,hsv_v=.6,hsv_h=.01,close_mosaic=6,patience=12,verbose=False)
