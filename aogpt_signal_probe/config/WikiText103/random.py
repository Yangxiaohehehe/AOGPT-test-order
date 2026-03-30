# Random training with standard validation loss and extra AR generalization loss.

out_dir = 'out-wikitext103-random-signal-probe-b64'
eval_interval = 250
eval_iters = 200
log_interval = 10

wandb_log = True
wandb_project = 'ao-gpt-signal-probe'
wandb_run_name = 'wikitext103-random-b64-signal-probe'

dataset = 'wikitext103'
batch_size = 64
block_size = 64
gradient_accumulation_steps = 2
permute_data = False
permute_seed = 42

model_type = 'aogpt'
aogpt_train_mode = 'Random'
main_eval_mode = 'Random'
generalization_eval_mode = 'AR'
n_layer = 4
n_head = 8
n_embd = 256
dropout = 0

learning_rate = 1e-3
max_iters = 20000
lr_decay_iters = 20000
min_lr = 1e-4
beta2 = 0.99
warmup_iters = 0

signal_probe = True
signal_probe_num_batches = 8
signal_probe_eval_only = True
signal_probe_save_local = True
signal_probe_wandb = True
