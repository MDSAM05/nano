"""Patch nanoGPT to accept a configurable random seed."""
from pathlib import Path

p = Path("train.py")
s = p.read_text()

seed_line = "seed = 1337  # configurable random seed for controlled experiments\n"
marker = "config_keys = [k for k,v in globals().items()"
if "seed = 1337  # configurable random seed for controlled experiments" not in s:
    if marker not in s:
        raise SystemExit("Could not find config_keys declaration in train.py")
    s = s.replace(marker, seed_line + marker, 1)

needle = "torch.manual_seed(1337 + seed_offset)"
replacement = "torch.manual_seed(seed + seed_offset)"
if needle in s:
    s = s.replace(needle, replacement, 1)
elif replacement not in s:
    raise SystemExit("Could not find expected torch.manual_seed line in train.py")

p.write_text(s)
print("Patched train.py: configurable --seed is now supported.")
