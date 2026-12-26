import cv2,numpy as np
s=cv2.imdecode(np.fromfile("runs/sheet.jpg",np.uint8),1)
cv2.imencode(".jpg",s[-1000:])[1].tofile("runs/m.jpg")
