import torch, os
for p in [r'ckpts_kernel_v3\snf_kernel_wolff_L16_ns64.pt',
          r'ckpts_kernel_v3_L32\snf_kernel_wolff_L32_ns64.pt',
          r'ckpts_kernel_v3_L64_wolff\snf_kernel_wolff_L64_ns64.pt']:
    if not os.path.isfile(p):
        print(f"missing: {p}"); continue
    d = torch.load(p, map_location='cpu', weights_only=False)
    keys = [k for k in d.keys() if k != 'flow_state']
    print(f"{p}: keys={keys}")
    print(f"  best_ESS={d.get('best_ESS','?')}, L={d.get('L','?')}, "
          f"n_step={d.get('n_step','?')}, kernel={d.get('kernel','?')}")
