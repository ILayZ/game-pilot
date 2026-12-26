"""Продолжить прерванное обучение: .venv-det/Scripts/python det/resume.py"""
from ultralytics import YOLO,settings
settings.update({'sync':False})                      # не отправлять статистику
if __name__=='__main__':
    YOLO('det/fit/a/weights/last.pt').train(resume=True)
