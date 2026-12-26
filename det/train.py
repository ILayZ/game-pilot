"""Обучить маленькую сеть: .venv-det/Scripts/python det/train.py [ЭПОХИ]"""
import os,sys
os.environ['YOLO_OFFLINE']='0'
from ultralytics import YOLO,settings
settings.update({'sync':False})                      # не отправлять статистику
if __name__=='__main__':
    m=YOLO('det/yolov8n.pt')
    m.train(data='det/set.yaml',epochs=int(sys.argv[1]) if len(sys.argv)>1 else 40,imgsz=512,batch=16,freeze=10,device='cpu',workers=2,cache='ram',
            project=os.path.abspath('det/fit'),name='a',exist_ok=True,plots=False,hsv_v=.6,hsv_h=.01,close_mosaic=8,patience=15,verbose=False)
