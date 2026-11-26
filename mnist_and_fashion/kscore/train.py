import argparse
from tempfile import NamedTemporaryFile
import subprocess
import sys
import json

import dmlcloud as dml
import torch
import matplotlib.pyplot as plt
import einops
import numpy as np
from omegaconf import OmegaConf
from pathlib import Path

from .datasets import get_dataset, ClassBatchSampler
from .util import to_rgb


import ssl
ssl._create_default_https_context = ssl._create_stdlib_context



class TrainStage(dml.Stage):

    def pre_stage(self):
        self.train_dataset, self.val_dataset = get_dataset(self.config.dataset)
        
        self.train_sampler = ClassBatchSampler(
            self.train_dataset, 
            classes_per_batch=self.config.classes_per_batch, 
            batch_size=self.config.batch_size,
            max_classes=self.config.max_classes,
            seed = self.config.seed,
        )
        self.train_loader = torch.utils.data.DataLoader(
            self.train_dataset, 
            batch_sampler=self.train_sampler,
            num_workers=8,
        )

        if self.config.encoder:
            self.encoder = dml.obj_from_cfg(self.config.encoder).to(self.device)
            self.encoder.requires_grad_(False)
            self.encoder.eval()
        else:
            self.encoder = None

        self.model = dml.obj_from_cfg(self.config.model).to(self.device)
        self.model.requires_grad_(True)
        self.model.train()

        if dml.is_root():
            print('Model parameters:', sum(p.numel() for p in self.model.parameters()))
        
        if self.config.compile:
            self.model.compile()

        self.model = torch.nn.parallel.DistributedDataParallel(
            self.model, 
            find_unused_parameters=False,
        )

        self.loss_functions = torch.nn.ModuleList()
        for _ in range(self.train_sampler.max_classes):
            self.loss_functions.append(dml.obj_from_cfg(self.config.loss_fn))
        self.loss_functions.to(self.device)

        self.optim = dml.obj_from_cfg(
            self.config.optimizer,
            params = self.model.parameters(),
            lr = dml.scale_lr(self.config.lr),
        )

        linear_rampup = torch.optim.lr_scheduler.LinearLR(self.optim, start_factor=1e-3, total_iters=self.config.lr_rampup)
        if self.config.lr_cosine_annealing:
            cosine_annealing = torch.optim.lr_scheduler.CosineAnnealingLR(self.optim, T_max=self.config.max_steps - self.config.lr_rampup)
            self.scheduler = torch.optim.lr_scheduler.SequentialLR(self.optim, schedulers=[linear_rampup, cosine_annealing], milestones=[self.config.lr_rampup])
        else:
            self.scheduler = linear_rampup

        if self.config.feature_encoder:
            raise NotImplementedError
        else:
            self.feature_encoder = None


    @torch.no_grad()
    def decode(self, x: torch.Tensor, to_numpy: bool = True) -> np.ndarray | torch.Tensor:
        if self.encoder is not None:
            with torch.amp.autocast(self.device.type, enabled=self.config.bfloat16, dtype=torch.bfloat16):
                z_q = self.encoder.quantize(x).values  # B, H, W, C
                reconstructed = self.encoder.decode(z_q)  # B, C, H, W
        else:
            reconstructed = x
            reconstructed = x.permute(0, 3, 1, 2)  # B, H, W, C -> B, C, H, W
        rgb  = to_rgb(reconstructed, to_numpy=to_numpy)
        return rgb

    @torch.no_grad()
    def get_targets(self, batch_X: torch.Tensor, batch_y: torch.Tensor) -> torch.Tensor:
        if self.encoder is None:
            return einops.rearrange(batch_X, 'b c h w -> b h w c').contiguous()
        else:
            with torch.amp.autocast(self.device.type, enabled=self.config.bfloat16, dtype=torch.bfloat16):
                z = self.encoder.encode(batch_X)  # B, H, W, C
            return z.float()
    
    @torch.no_grad()
    def get_noise(self, batch_X: torch.Tensor, batch_y: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        shape = (batch_X.size(0), *self.config.input_shape)
        noise = self.config.noise_scale * torch.randn(shape, device=self.device)
        return noise

    def sample_train(self, batch_X: torch.Tensor, batch_y: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        noise = self.get_noise(batch_X, batch_y, targets)
        with torch.amp.autocast(self.device.type, enabled=self.config.bfloat16, dtype=torch.bfloat16):
            out = self.model(noise, batch_y)  # B, C, H, W
            out = einops.rearrange(out, 'b c h w -> b h w c')
        return out.float()

    @torch.no_grad()
    def sample_eval(self, num_samples: int, label: int, generator = None) -> torch.Tensor:
        noise = torch.randn((num_samples, *self.config.input_shape), device=self.device, generator=generator)
        noise = self.config.noise_scale * noise
        labels = torch.full((num_samples,), label, dtype=torch.long, device=self.device)
        with torch.amp.autocast(self.device.type, enabled=self.config.bfloat16, dtype=torch.bfloat16):
            out = self.model(noise, labels)  # B, C, H, W
            out = einops.rearrange(out, 'b c h w -> b h w c')
        return out.float()
    
    @torch.no_grad()
    def make_predictions(self, samples_per_class: int, seed: int | None = None) -> np.ndarray:
        generator = torch.Generator(device=self.device)
        if seed is not None:
            generator.manual_seed(seed)

        num_classes = self.train_sampler.max_classes
        classes = list(range(num_classes))
        my_classes = classes[dml.rank()::dml.world_size()]

        my_preds = []
        for cls in my_classes:
            preds = self.sample_eval(samples_per_class, cls)
            preds = self.decode(preds, to_numpy=False)
            my_preds.append(preds)

        my_preds = torch.cat(my_preds, dim=0)

        shape_list = [None for _ in range(dml.world_size())]
        torch.distributed.all_gather_object(shape_list, my_preds.shape)

        # all_gather requires tensors to be on gpu for uneven sizes due to a gloo bug
        tensor_list = [torch.empty(shape, dtype=my_preds.dtype, device=my_preds.device) for shape in shape_list]
        torch.distributed.all_gather(tensor_list, my_preds)

        all_preds = torch.cat(tensor_list, dim=0)
        return all_preds.cpu().numpy()

    @torch.no_grad()
    def save_images(self, path, preds):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        indices = torch.randperm(preds.shape[0])
        preds_out = self.decode(preds)
        fig, axs = plt.subplots(2, 4, figsize=(8, 4))
        for j, ax in enumerate(axs.flatten()):
            ax.imshow(preds_out[indices[j].item()])
            ax.axis('off')
        plt.tight_layout()
        plt.savefig(path)
        plt.close(fig)

    def calculate_loss(self, preds, targets, labels):
        loss = 0.0
        classes = torch.unique(labels)
        for cls in classes:
            loss_fn = self.loss_functions[cls.item()]

            mask = (labels == cls.item())
            preds_cls = preds[mask].contiguous()
            targets_cls = targets[mask].contiguous()

            losses = loss_fn(preds_cls, targets_cls)
            
            loss += losses.pop('loss')
            for name, sub_loss in losses.items():
                self.log(f'losses/{name}', sub_loss)

        loss /= len(classes)  # average over classes in batch
        return loss


    def run(self):
        self.metric_prefix = 'train'
        self.model.train()
        max_steps = self.config.max_steps + 1  # +1 to ensure the last step is run for evaluation and checkpointing
        while self.global_step < max_steps: 
            for i, (batch_X, batch_y) in enumerate(self.train_loader):
                if self.global_step >= max_steps:
                    break

                batch_X = batch_X.to(self.device, non_blocking=True) 
                batch_y = batch_y.to(self.device, non_blocking=True)

                targets = self.get_targets(batch_X, batch_y)  # B, H, W, C
                preds = self.sample_train(batch_X, batch_y, targets)  # B, H, W, C

                preds.retain_grad()  # we want to monitor these
                loss = self.calculate_loss(preds, targets, batch_y)
                loss.backward()
                
                with torch.no_grad():
                    self.log('losses/total', loss)
                    self.log('diag/x_p2', preds.flatten(start_dim=1).norm(p=2.0, dim=1).mean(), prefixed=False)
                    self.log('diag/x_p1', preds.flatten(start_dim=1).norm(p=1.0, dim=1).mean(), prefixed=False)
                    self.log('diag/xgrad_p2', preds.grad.flatten(start_dim=1).norm(p=2.0, dim=None), prefixed=False)
                    self.log('misc/lr', self.optim.param_groups[0]['lr'], prefixed=False, synchronize=False)
                    for l, loss_fn in enumerate(self.loss_functions):
                        if hasattr(loss_fn, 'norm_factor'):
                            self.log(f'normfactors/cls_{l}', loss_fn.norm_factor, prefixed=False)

                if self.config.gradient_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.config.gradient_clip)
        
                if self.global_step >= self.config.warmup_steps:
                    self.optim.step()
                self.optim.zero_grad()  # IMPORTANT to release (fragmented) memory from .retain_grad()!
                if self.global_step >= self.config.warmup_steps:
                    self.scheduler.step()

                if dml.is_root() and self.pipe.run_dir is not None:
                    if self.global_step % self.config.plot_every == 0:
                        self.save_images(self.pipe.run_dir / 'preds' / f'{self.global_step}_preds.png', preds)

                    if self.global_step > 0 and self.global_step % self.config.save_every == 0:
                        self.save_checkpoint(self.pipe.run_dir / 'checkpoints' / f'step_{self.global_step:05d}.pt')
                
                if self.global_step > 0 and self.global_step % self.config.eval_every == 0:
                    self.evaluate()

                self.finish_step()
            self.next_epoch()


    def evaluate(self):
        if self.config.reference_batch is None:
            return
        
        dml.info('Evaluating...')        
        preds = self.make_predictions(
            samples_per_class=self.config.eval_samples_per_class,
            seed = self.config.seed,  # keep seed fixed for consistency
        )

        if dml.is_root():
            preds_file = NamedTemporaryFile(suffix='.npz', delete=False, delete_on_close=False)
            stats_file = NamedTemporaryFile(suffix='.json', delete=False, delete_on_close=False)
            with preds_file, stats_file:
                np.savez_compressed(preds_file.name, preds)
                dml.info(f'Saved predictions to {preds_file.name}')

                torch.cuda.empty_cache()
                cmd = [sys.executable, '-m', 'kscore.evaluator', '--out', stats_file.name, self.config.reference_batch, preds_file.name]
                process_result = subprocess.run(cmd, timeout=1800, capture_output=True, text=True)
                if process_result.returncode != 0:
                    dml.error(f'Evaluation process failed with return code {process_result.returncode}')
                else:
                    results = json.load(stats_file)
                    for metric, value in results.items():
                        self.log('metrics/' + metric, value, log_step=True, synchronize=False)

            torch.distributed.barrier()
        else:
            torch.distributed.barrier()


    def save_checkpoint(self, checkpoint_path):
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            'config': OmegaConf.to_container(self.config),
            'global_step': self.global_step,
            'current_epoch': self.current_epoch,
            'run_dir': self.pipe.run_dir.stem,
            'model_state': self.model.module.state_dict(),
            'optim_state': self.optim.state_dict(),
            'scheduler_state': self.scheduler.state_dict(),
        }
        torch.save(state, checkpoint_path)

    def load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        self.model.module.load_state_dict(checkpoint['model_state'])
        self.optim.load_state_dict(checkpoint['optim_state'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state'])


def get_run_name(config: dict) -> str:
    name = f'{config["dataset"]}'
    name += f'-{config["loss_type"]}'
    if 'nu' in config['loss_fn']:
        name += f'-nu{config["loss_fn"]["nu"]:.1f}'
    if 'detach' in config['loss_fn'] and not config['loss_fn']['detach']:
        name += '-kl'
    name += f'-k{config["kernel_width"]:.2f}'
    name += f'-p{config["p_norm"]:.2f}'
    return name


def parse_config() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--dataset', choices=['mnist', 'fashion', 'cifar10'], default='mnist')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--no-compile', action='store_true', help='disable compilation')
    parser.add_argument('-l', '--loss', choices=['rbf', 'lapl_sharp', 'matern_sharp', 'rq_sharp', 'naive_drift_rbf', 'naive_drift_lapl', 'drift_rbf', 'drift_lapl'], default='rbf')
    parser.add_argument('-k', '--kernel-width', type=float, default=0.5, help='kernel width relative to avg. p-norm')
    parser.add_argument('-p', '--p-norm', type=float, default=2.0, help='p-norm for distance calculation')
    parser.add_argument('--matern-nu', type=float, default=2.5, help='Matern smoothness (half-integer: 0.5, 1.5, 2.5, ...) for -l matern_sharp')
    parser.add_argument('--no-detach', action='store_true')

    args = parser.parse_args()
    dataset = args.dataset

    config = {
        'seed': args.seed,                      # Run seed
        'bfloat16': True,                       # Use bfloat16 ?
        'compile': not args.no_compile,         # Compile model ?

        'dataset': dataset,                     # Dataset to use for training
        'reference_batch': None,                # Path to reference batch for FID computations, or None to disable

        'max_steps': None,                      # Number of training steps
        'save_every': 5000,                     # Save checkpoint every N steps
        'eval_every': 5000,                     # Evaluate every N steps
        'plot_every': 100,                      # Plot predictions every N steps
        'warmup_steps': 300,                    # Number of warmup steps to calc statistics

        'batch_size': None,                     # Batch size per GPU
        'classes_per_batch': None,              # Number of different classes per batch
        'max_classes': None,                    # Maximum number of classes to use during training
        'eval_samples_per_class': 5000,         # Number of samples per class to generate

        'lr': None,                             # Base learning rate per batch (will be scaled by number of GPUs)
        'lr_rampup': None,                      # Number of linear lr rampup steps
        'lr_cosine_annealing': True,            # Whether to use cosine annealing
        'gradient_clip': 2.0,                   # Max norm for gradient clipping, or None to disable

        'model': None,                          # Model configuration
        'encoder': None,                        # Pretrained autoencoder, or None to disable
        'feature_encoder': None,                # Feature extractor for loss, or None to disable

        'input_shape': None,                    # Input shape for model
        'noise_scale': 1.0,                     # Std of input noise

        'loss_type': args.loss,                 # Type of loss to use
        'kernel_width': args.kernel_width,      # (Relative) kernel width for the loss
        'p_norm': args.p_norm,                  # Norm for the loss
        'loss_fn': None,                        # (Actual) loss function configuration

        'optimizer': {                          # Optimizer configuration
            'factory': 'torch.optim.AdamW',
            'betas': (0.95, 0.999),
            'weight_decay': 1e-4,
        },  
    }

    ########################################################
    # MNIST
    ########################################################
    if config['dataset'] == 'mnist':
        config['model'] = {
            'factory': 'kscore.model.DiT_S_2',
            'input_size': 28,
            'in_channels': 1,
            'num_classes': 10,
        }
        config.update({
            #'reference_batch': 'refs/ref_mnist_train0_50000.npz',
            'input_shape': (1, 28, 28),
            'batch_size': 480,
            'classes_per_batch': 5,
            'lr': 2e-4,
            'lr_rampup': 300,
            'max_steps': 12_000,
            'save_every': 2_000,
            'eval_every': 2_000,
        })

    ########################################################
    # FashionMNIST
    ########################################################
    if config['dataset'] == 'fashion':
        config['model'] = {
            'factory': 'kscore.model.DiT_S_2',
            'input_size': 28,
            'in_channels': 1,
            'num_classes': 10,
        }
        config.update({
            #'reference_batch': 'refs/ref_fashion_train0_50000.npz',
            'input_shape': (1, 28, 28),
            'batch_size': 480,
            'classes_per_batch': 5,
            'lr': 2e-4,
            'lr_rampup': 300,
            'max_steps': 16_000,
            'save_every': 2_000,
            'eval_every': 2_000,
        })

    ########################################################
    # Cifar10
    ########################################################
    if dataset == 'cifar10':
        config['model'] = {
            'factory': 'kscore.model.DiT_S_2',
            'input_size': 32,
            'in_channels': 3,
            'num_classes': 10,
        }
        config.update({
            #'reference_batch': 'refs/ref_cifar10_train0_50000.npz',
            'input_shape': (3, 32, 32),
            'batch_size': 320,
            'classes_per_batch': 5,
            'lr': 2e-4,
            'lr_rampup': 300,
            'max_steps': 12_000,
            'save_every': 2_000,
            'eval_every': 2_000,
        })


    ########################################################
    # Loss configs
    ########################################################
    if config['loss_type'] == 'rbf':
        config['loss_fn'] = {
            'factory': 'kscore.loss.RbfKdeKlLoss',
            'scale': config['kernel_width'],
            'p': config['p_norm'],
            'detach': not args.no_detach,
        }
    elif config['loss_type'] == 'lapl_sharp':
        config['loss_fn'] = {
            'factory': 'kscore.loss.LaplSharpKlLoss',
            'scale': config['kernel_width'],
            'p': config['p_norm'],
            'detach': not args.no_detach,
        }
    elif config['loss_type'] == 'matern_sharp':
        config['loss_fn'] = {
            'factory': 'kscore.loss.MaternSharpKlLoss',
            'scale': config['kernel_width'],
            'p': config['p_norm'],
            'nu': args.matern_nu,
            'detach': not args.no_detach,
        }
    elif config['loss_type'] == 'rq_sharp':
        config['loss_fn'] = {
            'factory': 'kscore.loss.RatQuadSharpKlLoss',
            'scale': config['kernel_width'],
            'p': config['p_norm'],
            'detach': not args.no_detach,
        }
    elif config['loss_type'] == 'naive_drift_rbf':
        config['loss_fn'] = {
            'factory': 'kscore.loss.NaiveDriftRbf',
            'scale': config['kernel_width'],
            'p': config['p_norm'],
        }
    elif config['loss_type'] == 'naive_drift_lapl':
        config['loss_fn'] = {
            'factory': 'kscore.loss.NaiveDriftLapl',
            'scale': config['kernel_width'],
            'p': config['p_norm'],
        }
    elif config['loss_type'] == 'drift_rbf':
        config['loss_fn'] = {
            'factory': 'kscore.loss.DriftRbfLoss',
            'scale': config['kernel_width'],
            'p': config['p_norm'],
        }
    elif config['loss_type'] == 'drift_lapl':
        config['loss_fn'] = {
            'factory': 'kscore.loss.DriftLaplLoss',
            'scale': config['kernel_width'],
            'p': config['p_norm'],
        }
    else:
        raise ValueError(f'Unsupported loss: {config["loss"]}')

    return config, args


def main():
    dml.init()

    config, args = parse_config()
    dml.seed(config['seed'])
    
    pipe = dml.Pipeline(
        config, 
        name=get_run_name(config)
    )
    pipe.append(
        TrainStage(),
    )

    if not args.test:
        #pipe.enable_wandb(project=f'drifting_{config["dataset"]}')
        pipe.enable_checkpointing(f"run_{config['seed']}")
    else:
        pipe.enable_checkpointing('checkpoints_test')

    pipe.run()


if __name__ == "__main__":
    try:
        main()
    finally:
        torch.distributed.destroy_process_group()