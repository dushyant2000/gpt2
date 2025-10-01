import os
import torch
import torch.distributed as dist
from torch.utils.data.dataloader import DataLoader
from torch.utils.data import DistributedSampler
from torch.distributed import init_process_group, destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
from models import GPT, GPTConfig
from dataset import ShakespeareDataset
from trainer import Trainer, TrainerConfig

# simple launch:
# python run.py
# DDP launch for e.g. 8 GPUs:
# torchrun --standalone --nproc_per_node=8 run.py

# set up DDP (distributed data parallel).
# torchrun command sets the env variables RANK, LOCAL_RANK, and WORLD_SIZE
ddp = int(os.environ.get('RANK', -1)) != -1 # is this a ddp run?
if ddp:
    # use of DDP atm demands CUDA, we set the device appropriately according to rank
    assert torch.cuda.is_available(), "for now i think we need CUDA for DDP"
    init_process_group(backend='nccl')
    ddp_rank = int(os.environ['RANK'])                  # global id of the process
    ddp_local_rank = int(os.environ['LOCAL_RANK'])      # id of the process in that particular node/machine
    ddp_world_size = int(os.environ['WORLD_SIZE'])      # total number of processes
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.
else:
    # vanilla, non-DDP run
    ddp_rank = 0
    ddp_local_rank = 0
    ddp_world_size = 1
    master_process = True
    # attempt to autodetect device
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    print(f"using device: {device}")

torch.manual_seed(1337)
if torch.cuda.is_available():
    torch.cuda.manual_seed(1337)

tconf = TrainerConfig(ddp=ddp, ddp_rank=ddp_rank, ddp_local_rank=ddp_local_rank, ddp_world_size=ddp_world_size)
train_dataset = ShakespeareDataset(T=tconf.sequence_len)
train_sampler = DistributedSampler(train_dataset, num_replicas=ddp_world_size, rank=ddp_local_rank, shuffle=True)   # ensures that each process only gets a unique slice of the dataset
train_dataloader = DataLoader(train_dataset, sampler=train_sampler, batch_size=tconf.batch_size, pin_memory=True)

model = GPT(GPTConfig(vocab_size=50304, use_rope=False))
model.to(device)
# model = torch.compile(model)
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])

trainer = Trainer(model, tconf, train_dataloader, train_sampler, device)
trainer.train()

if ddp:
    destroy_process_group()