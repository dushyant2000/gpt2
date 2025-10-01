import torch
from dataclasses import dataclass
import time
import inspect
import math
from tqdm import tqdm

@dataclass
class TrainerConfig:
    num_epochs: int = 1
    batch_size: int = 4
    sequence_len: int = 32
    tokens_batch_size: int = 2048
    grad_accum_steps: int = None  # will compute later
    
    # optimizer params
    weight_decay: float = 0.1
    learning_rate: float = 6e-4
    betas: tuple = (0.9, 0.95)
    eps: float = 1e-8

    # learning rate decay params
    max_lr: float = 6e-4
    min_lr: float = max_lr * 0.1
    warmup_steps: int = 10
    max_steps: int = 50

    # ddp params
    ddp: bool = False
    ddp_rank: int = 0
    ddp_local_rank: int = 0
    ddp_world_size: int = 1

    def __post_init__(self):
        if self.grad_accum_steps is None:
            self.grad_accum_steps = self.tokens_batch_size // (self.batch_size * self.sequence_len * self.ddp_world_size)

class Trainer:

    def __init__(self, model, config, dataloader, sampler, device):
        self.model = model
        self.config = config
        self.dataloader = dataloader
        self.sampler = sampler
        self.device = device
        self.device_type = torch.device(self.device).type

    # weight decay -> gradient descent with L2 normalization
    # done for regularization and generalization
    # stability of optimization
    # applied to linear/attention/mlp weights and embeddings
    # excluded - bias, layer norm weights
    def configure_optimizers(self, weight_decay, learning_rate, device_type):
        raw_model = self.model.module if self.config.ddp else self.model
        # start with all of the candidate parameters (that require grad)
        param_dict = {pn: p for pn, p in raw_model.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        if self.is_master_process():
            print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
            print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        
        # Create AdamW optimizer and use the fused version if it is available
        # fused -> kernel fusion, otherwise would have launched individual kernel for each model param optimization
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"
        if self.is_master_process():
            print(f"using fused AdamW: {use_fused}")
        
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=self.config.betas, eps=self.config.eps, fused=use_fused)
        return optimizer

    def get_lr(self, it):
        # 1) linear warmup for warmup_iters steps
        if it < self.config.warmup_steps:
            return self.config.max_lr * (it+1) / self.config.warmup_steps
        # 2) if it > lr_decay_iters, return min learning rate
        if it > self.config.max_steps:
            return self.config.min_lr
        # 3) in between, use cosine decay down to min learning rate
        decay_ratio = (it - self.config.warmup_steps) / (self.config.max_steps - self.config.warmup_steps)
        assert 0 <= decay_ratio <= 1
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))   # coeff starts at 1 and goes to 0
        return self.config.min_lr + coeff * (self.config.max_lr - self.config.min_lr)
    
    def is_master_process(self):
        return self.config.ddp_local_rank == 0

    def train(self):
        optimizer = self.configure_optimizers(weight_decay=self.config.weight_decay, learning_rate=self.config.learning_rate, device_type=self.device_type)
        for epoch in range(self.config.num_epochs):
            self.sampler.set_epoch(epoch)  # this ensures all replicas use a different random ordering for each epoch
            t0 = time.time()
            loss_accum = 0.0
            # you don’t clear the .grad buffers before the next forward–backward pass, you’ll end up adding the new gradients on top of the old ones.
            # That means updates will be based on stale + fresh gradients, which is almost never what you want (unless explicitly doing gradient accumulation).
            optimizer.zero_grad() 
            
            for step, (x, y) in enumerate(self.dataloader):
                x, y = x.to(self.device), y.to(self.device)
                
                # By default, DDP synchronizes gradients across all processes every time you call .backward()
                # But we want to let gradients accumulate locally, and do not want communication happening between processes
                # Once the gradients get accumulated, DDP synchronizes gradients across processes before optimizer step
                if self.config.ddp:
                    model.require_backward_grad_sync = ((step+1)%self.config.grad_accum_steps == 0)
                
                # with torch.autocast(device_type=self.device_type, dtype=torch.bfloat16):
                logits, loss = self.model(x, y)
                loss /= self.config.grad_accum_steps
                loss_accum += loss.detach()
                loss.backward()

                if (step+1)%self.config.grad_accum_steps == 0:
                    # It performs a collective across all processes and replaces loss_accum on every process with the average of all processes’ loss_accum values.
                    if self.config.ddp:
                        dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)
                    
                    # clipping grad norm -> take sum of square of gradient of all model params then sq root of that sum. If that exceeds the threshold then scale down the gradients
                    # you don't want to destabilize your training if your gradients are large because of a bad data batch
                    norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0) 

                    lr = self.get_lr(step)
                    for param_group in optimizer.param_groups:
                        param_group['lr'] = lr
                    optimizer.step()
                
                    if self.device_type == "cuda":
                        torch.cuda.synchronize() # wait for the GPU to finish work
                    t1 = time.time()
                    dt = (t1-t0)*1000
                    tokens_per_sec = (self.config.batch_size * self.config.sequence_len * self.config.grad_accum_steps) / (t1-t0)
                    if self.is_master_process():
                        print(f"epoch: {epoch} | iter: {step} | loss_accum: {loss_accum.item():.6f} | lr: {lr:.6f} | norm: {norm:.6f} | dt: {dt:.2f}ms | tok/sec: {tokens_per_sec:.2f}")

                    t0 = time.time()
                    loss_accum = 0.0
                    optimizer.zero_grad() 