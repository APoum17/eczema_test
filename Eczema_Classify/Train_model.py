# import ultralytics
from ultralytics import YOLO

### Define the main training function
def main():
    model = YOLO('/Users/adpm/Desktop/Temp_dataset shit/Models/yolo26l-cls.pt')  # Load the YOLOv8 Large classification model
    model = model.float()  # Force model to float32 to avoid MPS data type mismatches
    datasetPath = "/Users/adpm/Documents/dataset"

    batch_size = 32
    project = "/Users/adpm/Documents/dataset"
    experiment = "My-model"  # Fixed typo from 'experimnet'

    ### Train the model
    model.train(
        data=datasetPath,
        epochs=1,
        project=project,
        name=experiment,
        batch=batch_size,
        device='mps',
        imgsz=224,
        # patience=2,
        verbose=True,
        val=True,
        amp=False,  # Disable automatic mixed precision to avoid MPS data type mismatches
        workers=0  # Set to 0 for Mac compatibility to prevent multiprocessing issues
    )

if __name__ == "__main__":
    main()

# import torch
# from ultralytics import YOLO

# # Load a model
# model = YOLO("yolo26n.pt")  # load a pretrained model (recommended for training)

# # Train the model with MPS
# results = model.train(data="coco8.yaml", epochs=2, imgsz=224, device="mps")
