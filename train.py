import warnings,os
warnings.filterwarnings('ignore')
from ultralytics import YOLO


if __name__ == '__main__':
    model = YOLO(r'ultralytics\cfg\models\new11\SBDM-FUS.yaml')
    # model.load('yolo11n.pt') # loading pretrain weights
    model.train(data=r'D:\DataSets\data.yaml',
                cache=False,
                imgsz=512,
                epochs=300,
                batch=24,
                close_mosaic=0,
                workers=4,
                optimizer='SGD',
                project='runs/train',
                name='exp',
                )
