import torch
from dataclasses import dataclass
import time
import inspect
import math
from tqdm import tqdm

class TrainerConfig:
    num_epochs = 1
    batch_size = 4
    sequence_len = 32
    tokens_batch_size = 2048
    grad_accum_steps = tokens_batch_size // (batch_size * sequence_len)
    
    # optimizer params
    weight_decay = 0.1
    learning_rate = 6e-4
    betas = (0.9, 0.95)
    eps = 1e-8

    # learning rate decay params
    max_lr = 6e-4
    min_lr = max_lr * 0.1
    warmup_steps = 10
    max_steps = 50

class Trainer:

    def __init__(self, model, config, dataloader, device):
        self.model = model
        self.config = config
        self.dataloader = dataloader
        self.device = device

    # weight decay -> gradient descent with L2 normalization
    # done for regularization and generalization
    # stability of optimization
    # applied to linear/attention/mlp weights and embeddings
    # excluded - bias, layer norm weights
    def configure_optimizers(self, weight_decay, learning_rate, device_type):
        # start with all of the candidate parameters (that require grad)
        param_dict = {pn: p for pn, p in self.model.named_parameters()}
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
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        
        # Create AdamW optimizer and use the fused version if it is available
        # fused -> kernel fusion, otherwise would have launched individual kernel for each model param optimization
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"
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

    def train(self):
        optimizer = self.configure_optimizers(weight_decay=self.config.weight_decay, learning_rate=self.config.learning_rate, device_type=torch.device(self.device).type)
        for epoch in range(self.config.num_epochs):
            t0 = time.time()
            loss_accum = 0.0
            # you don’t clear the .grad buffers before the next forward–backward pass, you’ll end up adding the new gradients on top of the old ones.
            # That means updates will be based on stale + fresh gradients, which is almost never what you want (unless explicitly doing gradient accumulation).
            optimizer.zero_grad() 
            for step, (x, y) in enumerate(self.dataloader):
                x, y = x.to(self.device), y.to(self.device)
                logits, loss = self.model(x, y)
                loss /= self.config.grad_accum_steps
                loss_accum += loss.detach()
                loss.backward()

                if (step+1)%self.config.grad_accum_steps == 0:
                    # clipping grad norm -> take sum of square of gradient of all model params then sq root of that sum. If that exceeds the threshold then scale down the gradients
                    # you don't want to destabilize your training if your gradients are large because of a bad data batch
                    norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0) 

                    lr = self.get_lr(step)
                    for param_group in optimizer.param_groups:
                        param_group['lr'] = lr
                    optimizer.step()
                
                    # torch.cuda.synchronize()    # pauses the execution till the gpus finish their execution
                    t1 = time.time()
                    dt = (t1-t0)*1000
                    tokens_per_sec = (self.config.batch_size * self.config.sequence_len * self.config.grad_accum_steps) / (t1-t0)
                    print(f"epoch: {epoch} | iter: {step} | loss_accum: {loss_accum.item():.6f} | lr: {lr:.6f} | norm: {norm:.6f} | dt: {dt:.2f}ms | tok/sec: {tokens_per_sec:.2f}")

                    t0 = time.time()
                    loss_accum = 0.0
                    optimizer.zero_grad() 