from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r'runs/train/exp/weights/best.pt')
    model.val(data=r'data.yaml',
              imgsz=640,
              batch=4,
              split='val',
              save = True,
              show = False,
              )


