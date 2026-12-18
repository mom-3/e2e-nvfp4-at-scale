"""Plot three runs with the same trailing average and step numbering."""
import csv
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[1] / "results"
with (root / "dashboard/forward.csv").open() as f:
    rows = list(csv.DictReader(f))

svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 440" width="960" height="440">',
       '<rect width="960" height="440" fill="white"/>',
       '<g font-family="Arial, sans-serif" font-size="17" fill="#213649">',
       '<text x="21" y="32" font-size="20" font-weight="bold">Successful training responses</text>',
       '<text x="935" y="32" text-anchor="end">Sampler / trainer</text>']
for p in range(0, 51, 10):
    y = 367 - 6*p
    svg.append(f'<path d="M74 {y}H705" stroke="#dae2e6"/><text x="62" y="{y+6}" text-anchor="end">{p}%</text>')
for step in range(0, 601, 100):
    svg.append(f'<text x="{74+631*step/600}" y="394" text-anchor="middle">{step}</text>')
for run, name, color, end in [
        ("BF16", "BF16 / BF16", "#375F9F", 131),
        ("Mixed", "NVFP4 / NVFP4", "#00795C", 175),
        ("Mismatch", "NVFP4 / BF16", "#B74420", 347)]:
    data = [r for r in rows if r["run"] == run]
    assert [int(r["step"]) for r in data] == list(range(1, 601))
    values = [float(r["reward"]) for r in data]
    points = []
    for step, row in enumerate(data, 1):
        reward = mean(values[max(0, step-25):step])
        assert abs(reward - float(row["reward_25step"])) < 1e-10
        y = 367 - 600*reward
        points.append(f"{74+631*step/600:.2f},{y:.2f}")
    svg.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2.6" stroke-linejoin="round"/>')
    svg.append(f'<path d="M705 {y}L731 {end}" stroke="{color}" stroke-width="1.4"/><circle cx="705" cy="{y}" r="4" fill="{color}"/>')
    svg.append(f'<text x="740" y="{end+6}" fill="{color}" font-weight="bold">{name}</text>')
svg.append('<text x="390" y="426" text-anchor="middle">GRPO update</text></g></svg>')
(root / "figures/reward.svg").write_text("\n".join(svg)+"\n")
