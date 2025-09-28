from models import GPT, GPTConfig
import torch
from dataloader import DataLoaderLite
from trainer import Trainer, TrainerConfig

device = (
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
print("using device:", device)

tconf = TrainerConfig()
train_loader = DataLoaderLite(B=tconf.batch_size, T=tconf.sequence_len)
model = GPT(GPTConfig(vocab_size=50304))
model.to(device)
trainer = Trainer(model, tconf, train_loader)
trainer.train()