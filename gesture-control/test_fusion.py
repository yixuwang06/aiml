"""Run the fusion equivalence and gradient checks in the allocated RTX 5090 job."""
import json
import os
import torch

from model import GestureDetector


def check():
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.device_count() == 1
    assert "5090" in torch.cuda.get_device_name(0)
    torch.manual_seed(2026)
    baseline = GestureDetector(3, "sum").cuda().eval()
    torch.manual_seed(2026)
    gated = GestureDetector(3, "gated").cuda().eval()
    for key, param in baseline.state_dict().items():
        assert torch.equal(param, gated.state_dict()[key]), key
    frame = torch.rand(1, 3, 320, 320, device="cuda")
    with torch.no_grad():
        ref = baseline(frame)
    result = gated(frame)
    diff = max(float((a-b).abs().max().detach()) for a,b in zip(ref, result))
    assert diff == 0.0, diff
    sum(r.mean() for r in result).backward()
    grad = float(gated.gate.weight.grad.norm())
    assert grad > 0
    added = sum(p.numel() for p in gated.parameters()) - sum(p.numel() for p in baseline.parameters())
    assert added == 129
    print(json.dumps({"added_parameters": added, "initial_max_abs_diff": diff,
                      "gate_gradient_norm": grad, "device": torch.cuda.get_device_name(0)}))


if __name__ == "__main__":
    check()
