# -*- coding: utf-8 -*-
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(model=r'..\WH-YOLO\ultralytics\cfg\models\ROAD_debirs\WH-YOLO.yaml')
    model.train(data=r'..\WH-YOLO\ROAD_debirs_data.yaml',
                imgsz=640,
                epochs=200,
                batch=4,
                optimizer='SGD',
                close_mosaic=10,
                resume=False,
                project='runs/train',
                name='exp',
                single_cls=False,
                cache=False,
                seed=0
                )
