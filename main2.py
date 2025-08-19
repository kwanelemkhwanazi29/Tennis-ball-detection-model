import torch
import torch.nn as nn
import torchvision.transforms as transforms
import cv2
from torchvision.models.video import mc3_18
from pathlib import Path
import numpy as np

# =========================
# Load Model
# =========================
model = mc3_18(weights=None)   # same architecture
model.fc = nn.Linear(model.fc.in_features, 2)

state_dict = torch.load("models/tennis_hit_classifier_3d_best20250816.pth", map_location="cpu")
model.load_state_dict(state_dict)
model.eval()
print("✅ Model loaded successfully!")

# =========================
# Preprocessing
# =========================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((360, 640)),   # match training resolution
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.45, 0.45, 0.45], std=[0.225, 0.225, 0.225])
])


def load_video_frames(video_path):
    """ Load video and return list of frames in RGB """
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    return frames

def get_clips_from_frames(frames, clip_length=16, stride=1):
    """ Slice video into overlapping 8-frame clips """
    clips = []
    indices = []
    for i in range(0, len(frames) - clip_length + 1, stride):
        clip = frames[i:i+clip_length]
        clips.append(clip)
        indices.append(i)  # Save start frame index for reverse mapping
    return clips, indices

def prepare_clip_tensor(clip):
    """ Convert list of 8 frames to (1, 3, 8, H, W) tensor """
    tensor_frames = [transform(frame).unsqueeze(0) for frame in clip]
    stacked = torch.cat(tensor_frames, dim=0)  # (8, 3, H, W)
    clip_tensor = stacked.permute(1, 0, 2, 3).unsqueeze(0)  # (1, 3, 8, H, W)
    return clip_tensor

# =========================
# Prediction
# =========================
def predict_hits(video_path, threshold=0.4):
    frames = load_video_frames(video_path)
    clips, start_indices = get_clips_from_frames(frames)

    hit_frames = []
    frame_probs = np.zeros(len(frames))

    for clip, start_idx in zip(clips, start_indices):
        clip_tensor = prepare_clip_tensor(clip)
        with torch.no_grad():
            output = model(clip_tensor)
            prob = torch.softmax(output, dim=1)[0, 1].item()
        
        # Assign probability to the "center frame" of this clip
        center_idx = start_idx + len(clip)//2
        if center_idx < len(frame_probs):
            frame_probs[center_idx] = prob

        if prob > threshold:
            hit_frames.append(center_idx)

    return hit_frames, frame_probs

# =========================
# Mark hits & save video
# =========================
def mark_hit_frames(input_video_path, hit_frame_indices, output_video_path, hit_probs=None):
    cap = cv2.VideoCapture(input_video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Keep same type (mp4v)
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    frame_number = 0
    hit_frame_set = set(hit_frame_indices)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Always show probability if available
        if hit_probs is not None and frame_number < len(hit_probs):
            prob_text = f"Hit Probability: {hit_probs[frame_number]:.2f}"
            cv2.putText(frame, prob_text, (50, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 0), 3, cv2.LINE_AA)

        # Highlight hit frames
        if frame_number in hit_frame_set:
            cv2.rectangle(frame, (10, 10), (width - 10, height - 10), (0, 0, 255), 6)
            cv2.putText(frame, "HIT DETECTED", (50, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5, cv2.LINE_AA)

        out.write(frame)
        frame_number += 1

    cap.release()
    out.release()
    print(f"✅ Saved video with hits marked at: {output_video_path}")


# =========================
# Run
# =========================
video_path = "input_videos/testvideo.mp4"
output_path = "output_videos/marked_hits_testvideo.mp4"

hit_frames, hit_probs = predict_hits(video_path)
mark_hit_frames(video_path, hit_frames, output_path, hit_probs)
