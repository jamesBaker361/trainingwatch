import json
import os
import subprocess
import sys

import torch

from cond_schedule import ConditioningSchedule
from models import build_unet
from weight_stats import COMPONENTS, WeightTracker, component_of, group_of, list_snapshots, save_snapshot


def tiny():
    torch.manual_seed(0)
    return build_unet("tiny", cross_attention_dim=32)


def test_every_param_has_known_component():
    names = [n for n, _ in tiny().named_parameters()]
    comps = {component_of(group_of(n)) for n in names}
    assert comps <= set(COMPONENTS), comps - set(COMPONENTS)
    kv = [n for n in names if component_of(group_of(n)) == "cross_attn_kv"]
    assert kv and all("attn2" in n and (".to_k." in n or ".to_v." in n) for n in kv)


def test_tracker_drift_and_grads():
    m = tiny()
    tr = WeightTracker(m)
    assert tr.epoch_logs(m)["weights/drift_from_init/resnet"] == 0.0
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(1.1)
    logs = tr.epoch_logs(m)
    assert abs(logs["weights/drift_from_init/resnet"] - 0.1) < 1e-4
    assert abs(logs["weights/epoch_change/resnet"] - 0.1) < 1e-4
    out = m(torch.randn(2, 3, 32, 32), torch.tensor([1, 2]), encoder_hidden_states=torch.randn(2, 77, 32)).sample
    out.pow(2).mean().backward()
    tr.record_grads(m)
    logs = tr.epoch_logs(m)
    shares = [logs[f"grads/share/{g}"] for g in tr.groups]
    assert abs(sum(shares) - 1.0) < 1e-6


def test_analyze_end_to_end(tmp_path):
    runs = []
    for i, sched in enumerate(["cond", "cond:2,uncond", "uncond:2,cond"]):
        d = tmp_path / f"run{i}"
        m = tiny()
        s = ConditioningSchedule(sched, total_epochs=4)
        os.makedirs(d)
        json.dump({"schedule": sched, "segments": [vars(x) for x in s.segments]}, open(d / "run_info.json", "w"))
        g = torch.Generator().manual_seed(i)
        for e in range(0, 5, 2):
            save_snapshot(m, str(d), e)
            with torch.no_grad():
                for p in m.parameters():
                    p.add_(0.01 * torch.randn(p.shape, generator=g))
        assert list(list_snapshots(str(d))) == [0, 2, 4]
        runs.append(str(d))
    out = tmp_path / "analysis"
    r = subprocess.run([sys.executable, "analyze_weights.py", "--runs", *runs, "--out", str(out), "--spectral"],
                       capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__)))
    assert r.returncode == 0, r.stderr
    assert "WARNING" not in r.stdout  # shared init detected
    for f in ["component_within.csv", "group_vs_reference.csv", "change_rate_by_component.png",
              "divergence_by_component.png", "heatmap_divergence.png", "depth_drift.png"]:
        assert (out / f).exists(), f
