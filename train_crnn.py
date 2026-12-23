import random
import cv2
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from crnn_model import IndianPlateCRNN, CHAR2IDX, ctc_greedy_decode

STATES = ["DL", "MH", "KA", "TN", "HR", "PB", "CH", "UP", "GJ", "RJ"]
ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"

def generate_indian_plate():
    text = (
        random.choice(STATES)
        + "".join(random.choices(DIGITS, k=2))
        + "".join(random.choices(ALPHA, k=2))
        + "".join(random.choices(DIGITS, k=4))
    )
    img = np.ones((32, 128), dtype=np.uint8) * random.randint(210, 250)
    cv2.putText(img, text, (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (random.randint(0, 40),), 2)
    # Add slight noise/blur for real-world robustness
    if random.random() > 0.5:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    noise = np.random.normal(0, 8, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img, text

def get_batch(batch_size=32):
    imgs, targets, target_lengths = [], [], []
    for _ in range(batch_size):
        img, text = generate_indian_plate()
        imgs.append(img.astype(np.float32) / 255.0)
        encoded = [CHAR2IDX[c] for c in text]
        targets.extend(encoded)
        target_lengths.append(len(encoded))
    x = torch.tensor(np.array(imgs)).unsqueeze(1)  # (B, 1, 32, 128)
    y = torch.tensor(targets, dtype=torch.long)
    y_len = torch.tensor(target_lengths, dtype=torch.long)
    return x, y, y_len

if __name__ == "__main__":
    Path("models/crnn").mkdir(parents=True, exist_ok=True)
    model = IndianPlateCRNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)

    print("Training Custom PyTorch CRNN on Indian License Plates (250 steps)...")
    for step in range(1, 251):
        x, y, y_len = get_batch(32)
        log_probs = model(x)  # (W, B, C)
        input_lengths = torch.full((x.size(0),), log_probs.size(0), dtype=torch.long)
        loss = ctc_loss(log_probs, y, input_lengths, y_len)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 50 == 0:
            sample_pred = ctc_greedy_decode(log_probs[: , :1, :])[0]
            print(f"Step {step}/250 | CTC Loss: {loss.item():.4f} | Sample Pred: {sample_pred}")

    torch.save(model.state_dict(), "models/crnn/crnn_indian_plate.pth")
    print("Saved trained CRNN weights -> models/crnn/crnn_indian_plate.pth")
