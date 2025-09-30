from models import GPT, GPTConfig
import torch
from dataset import ShakespeareDataset
from trainer import Trainer, TrainerConfig
from torch.utils.data.dataloader import DataLoader

device = (
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
device="cpu"
print("using device:", device)

tconf = TrainerConfig()
train_dataset = ShakespeareDataset(T=tconf.sequence_len)
train_dataloader = DataLoader(train_dataset, batch_size=tconf.batch_size, shuffle=True)
model = GPT(GPTConfig(vocab_size=50304, use_rope=False))
model.to(device)
trainer = Trainer(model, tconf, train_dataloader, device)
trainer.train()