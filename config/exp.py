# Shared settings for all four experimental conditions.
# Override dataset, out_dir, max_iters, and seed from run_experiments.py.

out_dir = 'out-multitask'
eval_interval = 50
log_interval = 10
eval_iters = 20
eval_only = False
always_save_checkpoint = True
init_from = 'scratch'

wandb_log = False

dataset = 'multitask'

gradient_accumulation_steps = 1
batch_size = 16
block_size = 256

n_layer = 4
n_head = 4
n_embd = 128
dropout = 0.1
bias = False

learning_rate = 3e-4
max_iters = 500
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

decay_lr = True
warmup_iters = 50
lr_decay_iters = 500
min_lr = 3e-5

device = 'cuda'
dtype = 'float16'
compile = False

# Used by the small patch_train.py helper to make the seed configurable.
seed = 1337
