"""
Faseeh Training Pipeline
Handles the training loop, optimization, and checkpointing for Faseeh models.
"""

import os
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Union, Any
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np
from tqdm.auto import tqdm
import wandb
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup

try:
    from deepspeed import DeepSpeedEngine
    DEEPSPEED_AVAILABLE = True
except ImportError:
    DEEPSPEED_AVAILABLE = False
    print("Warning: DeepSpeed not available. Using standard PyTorch training.")

from ..model.modeling_faseeh import FaseehForCausalLM
from ..model.configuration_faseeh import FaseehConfig
from ..tokenizer import FaseehTokenizer
from ..data.hf_datasets import ArabicDataset
from ..data.provenance import DataProvenanceTracker


class FaseehTrainer:
    """Trainer for Faseeh models with DeepSpeed support."""
    
    def __init__(
        self,
        model: FaseehForCausalLM,
        tokenizer: FaseehTokenizer,
        train_dataset: Dataset,
        eval_dataset: Optional[Dataset] = None,
        config: Optional[Dict] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.config = config or self._get_default_config()
        
        # Set up device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # Initialize optimizer and scheduler
        self.optimizer = None
        self.scheduler = None
        self.engine = None  # DeepSpeed engine
        
        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_eval_loss = float('inf')
        
        # Set up logging
        self.use_wandb = self.config.get('use_wandb', False) and wandb is not None
        if self.use_wandb:
            wandb.init(
                project=self.config.get('wandb_project', 'faseeh'),
                entity=self.config.get('wandb_entity'),
                name=self.config.get('run_name'),
                config=self.config
            )
        
        # Set up provenance tracking
        self.provenance_tracker = DataProvenanceTracker(
            enabled=self.config.get('track_provenance', True)
        )
    
    def _get_default_config(self) -> Dict:
        """Get default training configuration."""
        return {
            'num_epochs': 3,
            'per_device_train_batch_size': 2,
            'per_device_eval_batch_size': 2,
            'gradient_accumulation_steps': 8,
            'learning_rate': 3e-4,
            'weight_decay': 0.01,
            'warmup_ratio': 0.05,
            'lr_scheduler_type': 'cosine',
            'fp16': True,
            'bf16': False,
            'max_grad_norm': 1.0,
            'logging_steps': 10,
            'eval_steps': 500,
            'save_steps': 1000,
            'output_dir': './outputs',
            'overwrite_output_dir': True,
            'save_total_limit': 3,
            'load_best_model_at_end': True,
            'metric_for_best_model': 'eval_loss',
            'greater_is_better': False,
            'use_wandb': False,
            'track_provenance': True,
            'deepspeed': {
                'enabled': DEEPSPEED_AVAILABLE,
                'stage': 3,
                'offload_optimizer': False,
                'offload_param': False,
            }
        }
    
    def _create_optimizer_and_scheduler(self, num_training_steps: int):
        """Create optimizer and learning rate scheduler."""
        # Separate weights for decay and no decay
        no_decay = ["bias", "layer_norm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in self.model.named_parameters() 
                          if not any(nd in n for nd in no_decay)],
                "weight_decay": self.config['weight_decay'],
            },
            {
                "params": [p for n, p in self.model.named_parameters() 
                          if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        
        self.optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters,
            lr=self.config['learning_rate'],
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        
        # Create scheduler
        if self.config['lr_scheduler_type'] == 'linear':
            self.scheduler = get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=int(num_training_steps * self.config['warmup_ratio']),
                num_training_steps=num_training_steps,
            )
        elif self.config['lr_scheduler_type'] == 'cosine':
            self.scheduler = get_cosine_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=int(num_training_steps * self.config['warmup_ratio']),
                num_training_steps=num_training_steps,
                num_cycles=0.5,
            )
        else:
            self.scheduler = None
    
    def _prepare_deepspeed(self):
        """Prepare model for DeepSpeed training."""
        if not DEEPSPEED_AVAILABLE or not self.config['deepspeed']['enabled']:
            return
        
        # DeepSpeed configuration
        ds_config = {
            "train_batch_size": self.config['per_device_train_batch_size'] * 
                             torch.cuda.device_count() * 
                             self.config['gradient_accumulation_steps'],
            "gradient_accumulation_steps": self.config['gradient_accumulation_steps'],
            "fp16": {
                "enabled": self.config['fp16'],
            },
            "bf16": {
                "enabled": self.config['bf16'],
            },
            "zero_optimization": {
                "stage": self.config['deepspeed']['stage'],
                "offload_optimizer": {
                    "device": "cpu" if self.config['deepspeed']['offload_optimizer'] else "none",
                    "pin_memory": True,
                },
                "offload_param": {
                    "device": "cpu" if self.config['deepspeed']['offload_param'] else "none",
                    "pin_memory": True,
                },
                "overlap_comm": True,
                "contiguous_gradients": True,
            },
            "gradient_clipping": self.config['max_grad_norm'],
            "steps_per_print": self.config['logging_steps'],
            "wall_clock_breakdown": False,
        }
        
        # Override with config file if provided
        deepspeed_config_path = self.config.get('deepspeed_config')
        if deepspeed_config_path and os.path.exists(deepspeed_config_path):
            with open(deepspeed_config_path, 'r') as f:
                ds_config.update(json.load(f))
        
        self.model, self.optimizer, _, self.scheduler = deepspeed.initialize(
            model=self.model,
            optimizer=self.optimizer,
            model_parameters=self.model.parameters(),
            config=ds_config,
        )
        self.engine = self.model  # DeepSpeed engine
    
    def train(self):
        """Main training loop."""
        # Prepare data loaders
        train_dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.config['per_device_train_batch_size'],
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            drop_last=True,
        )
        
        eval_dataloader = None
        if self.eval_dataset is not None:
            eval_dataloader = DataLoader(
                self.eval_dataset,
                batch_size=self.config['per_device_eval_batch_size'],
                shuffle=False,
                num_workers=4,
                pin_memory=True,
                drop_last=False,
            )
        
        # Calculate training steps
        num_update_steps_per_epoch = len(train_dataloader) // self.config['gradient_accumulation_steps']
        num_update_steps_per_epoch = max(num_update_steps_per_epoch, 1)
        num_training_steps = self.config['num_epochs'] * num_update_steps_per_epoch
        
        # Create optimizer and scheduler
        self._create_optimizer_and_scheduler(num_training_steps)
        
        # Prepare DeepSpeed if enabled
        self._prepare_deepspeed()
        
        # Resume from checkpoint if specified
        if self.config.get('resume_from_checkpoint'):
            self._load_checkpoint(self.config['resume_from_checkpoint'])
        
        # Training loop
        print(f"Starting training for {self.config['num_epochs']} epochs")
        print(f"  Batch size per device: {self.config['per_device_train_batch_size']}")
        print(f"  Gradient accumulation steps: {self.config['gradient_accumulation_steps']}")
        print(f"  Effective batch size: {self.config['per_device_train_batch_size'] * torch.cuda.device_count() * self.config['gradient_accumulation_steps']}")
        print(f"  Total training steps: {num_training_steps}")
        
        self.model.train()
        total_loss = 0.0
        
        for epoch in range(self.config['num_epochs']):
            self.epoch = epoch
            epoch_loss = 0.0
            
            progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{self.config['num_epochs']}")
            
            for step, batch in enumerate(progress_bar):
                # Move batch to device
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                # Forward pass
                if self.engine is not None:  # DeepSpeed
                    outputs = self.engine(**batch)
                    loss = outputs.loss
                else:  # Standard PyTorch
                    outputs = self.model(**batch)
                    loss = outputs.loss
                
                # Backward pass
                if self.engine is not None:  # DeepSpeed handles backward internally
                    self.engine.backward(loss)
                else:
                    loss.backward()
                
                # Gradient accumulation
                if (step + 1) % self.config['gradient_accumulation_steps'] == 0:
                    # Gradient clipping
                    if self.engine is not None:
                        # DeepSpeed handles gradient clipping internally
                        pass
                    else:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['max_grad_norm'])
                    
                    # Optimizer step
                    if self.engine is not None:
                        self.engine.step()
                    else:
                        self.optimizer.step()
                    
                    # Scheduler step
                    if self.scheduler is not None:
                        self.scheduler.step()
                    
                    # Zero gradients
                    if self.engine is not None:
                        # DeepSpeed handles zero_grad internally
                        pass
                    else:
                        self.optimizer.zero_grad()
                    
                    self.global_step += 1
                    
                    # Logging
                    if self.global_step % self.config['logging_steps'] == 0:
                        lr = self.scheduler.get_last_lr()[0] if self.scheduler else self.config['learning_rate']
                        loss_value = loss.item()
                        total_loss += loss_value
                        epoch_loss += loss_value
                        
                        logs = {
                            "train/loss": loss_value,
                            "train/learning_rate": lr,
                            "train/epoch": self.epoch + (step + 1) / len(train_dataloader),
                            "train/step": self.global_step,
                        }
                        
                        if self.use_wandb:
                            wandb.log(logs)
                        
                        progress_bar.set_postfix({
                            "loss": f"{loss_value:.4f}",
                            "lr": f"{lr:.2e}",
                        })
                    
                    # Evaluation
                    if (self.global_step % self.config['eval_steps'] == 0) and (eval_dataloader is not None):
                        eval_loss = self._evaluate(eval_dataloader)
                        logs = {"eval/loss": eval_loss}
                        if self.use_wandb:
                            wandb.log(logs, step=self.global_step)
                        
                        # Save best model
                        if eval_loss < self.best_eval_loss:
                            self.best_eval_loss = eval_loss
                            if self.config['load_best_model_at_end']:
                                self._save_checkpoint(
                                    os.path.join(self.config['output_dir'], "best_model"),
                                    is_best=True
                                )
                        
                        # Back to training mode
                        self.model.train()
                    
                    # Checkpoint saving
                    if self.global_step % self.config['save_steps'] == 0:
                        self._save_checkpoint(
                            os.path.join(self.config['output_dir'], f"checkpoint-{self.global_step}")
                        )
            
            # End of epoch evaluation
            if eval_dataloader is not None:
                eval_loss = self._evaluate(eval_dataloader)
                logs = {"eval/epoch_loss": eval_loss, "epoch": self.epoch + 1}
                if self.use_wandb:
                    wandb.log(logs, step=self.global_step)
                
                print(f"Epoch {epoch+1} - Eval Loss: {eval_loss:.4f}")
            
            # End of epoch checkpoint
            self._save_checkpoint(
                os.path.join(self.config['output_dir'], f"epoch-{epoch+1}")
            )
        
        # Final evaluation and save
        if eval_dataloader is not None:
            final_eval_loss = self._evaluate(eval_dataloader)
            print(f"Final evaluation loss: {final_eval_loss:.4f}")
        
        # Save final model
        self._save_checkpoint(
            os.path.join(self.config['output_dir'], "final_model")
        )
        
        # Finish wandb run
        if self.use_wandb:
            wandb.finish()
        
        print("Training completed!")
    
    def _evaluate(self, eval_dataloader: DataLoader) -> float:
        """Evaluate the model on the evaluation dataset."""
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        
        with torch.no_grad():
            for batch in tqdm(eval_dataloader, desc="Evaluating"):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                if self.engine is not None:  # DeepSpeed
                    outputs = self.engine(**batch)
                else:  # Standard PyTorch
                    outputs = self.model(**batch)
                
                loss = outputs.loss
                batch_size = batch['input_ids'].size(0)
                
                total_loss += loss.item() * batch_size
                total_samples += batch_size
        
        avg_loss = total_loss / max(total_samples, 1)
        return avg_loss
    
    def _save_checkpoint(self, path: str, is_best: bool = False):
        """Save model checkpoint."""
        os.makedirs(path, exist_ok=True)
        
        # Save model and tokenizer
        if self.engine is not None:  # DeepSpeed
            self.engine.save_pretrained(path)
        else:
            self.model.save_pretrained(path)
        
        self.tokenizer.save_pretrained(path)
        
        # Save training state
        training_state = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'best_eval_loss': self.best_eval_loss,
            'config': self.config,
        }
        
        torch.save(training_state, os.path.join(path, 'training_state.bin'))
        
        # Save provenance info
        if self.config.get('track_provenance', True):
            self.provenance_tracker.save(os.path.join(path, 'provenance.json'))
        
        if is_best:
            print(f"Saved best model to {path}")
        else:
            print(f"Saved checkpoint to {path}")
    
    def _load_checkpoint(self, path: str):
        """Load model from checkpoint."""
        print(f"Loading checkpoint from {path}")
        
        # Load model
        if os.path.exists(os.path.join(path, 'pytorch_model.bin')):
            # Standard PyTorch checkpoint
            self.model = FaseehForCausalLM.from_pretrained(path)
            self.tokenizer = FaseehTokenizer.from_pretrained(path)
        else:
            # Try to load as directory
            self.model = FaseehForCausalLM.from_pretrained(path)
            self.tokenizer = FaseehTokenizer.from_pretrained(path)
        
        self.model.to(self.device)
        
        # Load training state if exists
        training_state_path = os.path.join(path, 'training_state.bin')
        if os.path.exists(training_state_path):
            training_state = torch.load(training_state_path, map_location=self.device)
            self.epoch = training_state.get('epoch', 0)
            self.global_step = training_state.get('global_step', 0)
            self.best_eval_loss = training_state.get('best_eval_loss', float('inf'))
            # Update config if needed
            if 'config' in training_state:
                self.config.update(training_state['config'])
        
        print(f"Loaded checkpoint from epoch {self.epoch}, step {self.global_step}")


def main():
    """CLI entry point for training."""
    import argparse
    from ..model.configuration_faseeh import FaseehConfig
    from ..model.modeling_faseeh import FaseehForCausalLM
    from ..tokenizer import FaseehTokenizer
    from ..data.hf_datasets import ArabicDataset
    
    parser = argparse.ArgumentParser(description="Train Faseeh model")
    parser.add_argument(
        "--model-config",
        type=str,
        default="configs/model_config.json",
        help="Path to model configuration file"
    )
    parser.add_argument(
        "--tokenizer-path",
        type=str,
        required=True,
        help="Path to trained tokenizer"
    )
    parser.add_argument(
        "--train-data",
        type=str,
        required=True,
        help="Path to training dataset"
    )
    parser.add_argument(
        "--eval-data",
        type=str,
        help="Path to evaluation dataset"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./outputs",
        help="Output directory for checkpoints"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Batch size per device"
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=8,
        help="Gradient accumulation steps"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--deepspeed-config",
        type=str,
        help="Path to DeepSpeed configuration file"
    )
    parser.add_argument(
        "--use-wandb",
        action="store_true",
        help="Use Weights & Biases for logging"
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="faseeh",
        help="Weights & Biases project name"
    )
    parser.add_argument(
        "--wandb-entity",
        type=str,
        help="Weights & Biases entity name"
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        help="Path to checkpoint to resume from"
    )
    
    args = parser.parse_args()
    
    # Load model config
    if os.path.exists(args.model_config):
        with open(args.model_config, 'r') as f:
            model_config_dict = json.load(f)
        model_config = FaseehConfig(**model_config_dict)
    else:
        # Use default config
        model_config = FaseehConfig()
        print(f"Warning: Model config {args.model_config} not found, using default")
    
    # Load tokenizer
    tokenizer = FaseehTokenizer.from_pretrained(args.tokenizer_path)
    
    # Create model
    model = FaseehForCausalLM(model_config)
    
    # Load datasets
    train_dataset = ArabicDataset(args.train_data, tokenizer)
    eval_dataset = None
    if args.eval_data:
        eval_dataset = ArabicDataset(args.eval_data, tokenizer)
    
    # Prepare training config
    train_config = {
        'num_epochs': args.epochs,
        'per_device_train_batch_size': args.batch_size,
        'per_device_eval_batch_size': args.batch_size,
        'gradient_accumulation_steps': args.gradient_accumulation_steps,
        'learning_rate': args.learning_rate,
        'output_dir': args.output_dir,
        'use_wandb': args.use_wandb,
        'wandb_project': args.wandb_project,
        'wandb_entity': args.wandb_entity,
        'deepspeed_config': args.deepspeed_config,
        'resume_from_checkpoint': args.resume_from_checkpoint,
    }
    
    # Create trainer
    trainer = FaseehTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        config=train_config,
    )
    
    # Start training
    trainer.train()


if __name__ == "__main__":
    main()
