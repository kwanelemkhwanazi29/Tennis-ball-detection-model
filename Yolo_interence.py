from ultralytics import YOLO # type: ignore

model = YOLO('yolov8x')


##path = r"C:\Users\kwane\OneDrive\Desktop\03. Python work\05 Tennis detection system\"
##model.predict(r"C:\Users\kwane\OneDrive\Desktop\03. Python work\05 Tennis detection system\image.png", save=True)
result = model.track("input_video.mp4",conf=0.2, save=True)
#print(result)
#print("boxes:")
#for box in result[0].boxes:
#   print(box)

