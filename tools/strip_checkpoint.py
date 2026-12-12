"""Remove thop profiling buffers (total_ops / total_params) from a training checkpoint
and verify that the result loads into PHVIISPNet with strict=True."""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from net.phvi_ispnet import PHVIISPNet  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src')
    p.add_argument('dst')
    args = p.parse_args()
    state = torch.load(args.src, map_location='cpu')
    clean = {k: v for k, v in state.items() if not k.endswith(('total_ops', 'total_params'))}
    PHVIISPNet().load_state_dict(clean, strict=True)
    torch.save(clean, args.dst)
    print(f'{len(state)} -> {len(clean)} entries, '
          f'{sum(v.numel() for v in clean.values()):,} values, saved to {args.dst}')


if __name__ == '__main__':
    main()
