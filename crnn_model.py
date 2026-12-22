import torch
import torch.nn as nn

CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHAR2IDX = {c: i + 1 for i, c in enumerate(CHARS)}  # 0 reserved for CTC blank
IDX2CHAR = {i + 1: c for i, c in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1  # 37 classes (36 chars + 1 blank)

class IndianPlateCRNN(nn.Module):
    def __init__(self, img_h=32, num_channels=1, num_classes=NUM_CLASSES, hidden_size=256):
        super().__init__()
        # CNN Feature Extractor: (B, 1, 32, 128) -> (B, 512, 1, 32)
        self.cnn = nn.Sequential(
            nn.Conv2d(num_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 16 x 64

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 8 x 32

            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),  # 4 x 32

            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((4, 1), (4, 1)),  # 1 x 32
        )

        # Sequence Modeling (2-layer BiLSTM)
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=False
        )
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        # x: (B, 1, 32, 128)
        conv = self.cnn(x)               # (B, 512, 1, W)
        conv = conv.squeeze(2)           # (B, 512, W)
        conv = conv.permute(2, 0, 1)     # (W, B, 512) -> Time-major for CTC
        rnn_out, _ = self.rnn(conv)      # (W, B, 512)
        logits = self.fc(rnn_out)        # (W, B, num_classes)
        return nn.functional.log_softmax(logits, dim=2)

def ctc_greedy_decode(log_probs):
    # log_probs: (W, B, num_classes)
    preds = log_probs.argmax(dim=2).permute(1, 0)  # (B, W)
    results = []
    for seq in preds:
        chars = []
        prev = 0
        for idx in seq.tolist():
            if idx != 0 and idx != prev:
                chars.append(IDX2CHAR.get(idx, ""))
            prev = idx
        results.append("".join(chars))
    return results

if __name__ == "__main__":
    model = IndianPlateCRNN()
    dummy = torch.randn(2, 1, 32, 128)
    out = model(dummy)
    print(f"CRNN Ready! Output shape: {out.shape} | Decoded sample: {ctc_greedy_decode(out)}")
