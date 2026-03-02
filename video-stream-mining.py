
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import cv2
import numpy as np

# ----------------------------
#  Model Definition
# ----------------------------

class VideoModel(nn.Module):
    def __init__(self, num_classes=5):
        super(VideoModel, self).__init__()

        # Pretrained MobileNetV2
        base_model = models.mobilenet_v2(pretrained=True)

        # Remove final classifier layer
        self.feature_extractor = base_model.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # LSTM for temporal learning
        self.lstm = nn.LSTM(
            input_size=1280,   # MobileNet output size
            hidden_size=256,
            num_layers=1,
            batch_first=True
        )

        # Final classifier
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        # x shape: (batch, sequence, C, H, W)

        batch_size, seq_len, C, H, W = x.size()

        # Combine batch and sequence
        x = x.view(batch_size * seq_len, C, H, W)

        # Extract spatial features
        x = self.feature_extractor(x)
        x = self.pool(x)
        x = x.view(batch_size, seq_len, -1)

        # Temporal modeling
        lstm_out, _ = self.lstm(x)

        # Use last output
        final_output = lstm_out[:, -1, :]

        output = self.fc(final_output)

        return output


# ----------------------------
# 2️ Setup Device & Model
# ----------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = VideoModel(num_classes=5)
model = model.to(device)
model.eval()  # inference mode


# ----------------------------
# 3️ Image Preprocessing
# ----------------------------

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


# ----------------------------
# 4️ Real-Time Video Streaming
# ----------------------------

WINDOW_SIZE = 16  # number of frames per prediction
frame_buffer = []

cap = cv2.VideoCapture(0)  # webcam

print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Transform frame
    tensor_frame = transform(rgb_frame)

    # Add to buffer
    frame_buffer.append(tensor_frame)

    # Keep only last WINDOW_SIZE frames
    if len(frame_buffer) > WINDOW_SIZE:
        frame_buffer.pop(0)

    # When buffer is full → predict
    if len(frame_buffer) == WINDOW_SIZE:
        input_tensor = torch.stack(frame_buffer)
        input_tensor = input_tensor.unsqueeze(0)  # add batch dimension
        input_tensor = input_tensor.to(device)

        with torch.no_grad():
            output = model(input_tensor)
            prediction = torch.argmax(output, dim=1).item()

        cv2.putText(
            frame,
            f"Predicted Class: {prediction}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    cv2.imshow("Video Stream Mining", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
