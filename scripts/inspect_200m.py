import pathlib, os, json, sys

# Check Kaggle input paths
paths_to_check = [
    '/kaggle/input/notebooks/heylelbenshachar/jervis-lite-200m',
    '/kaggle/input/notebooks/heylelbenshachar/jervis-lite-200m/jervis-lite-200m',
    '/kaggle/working/jervis-200m-cmd',
    '/kaggle/input/datasets/heylelbenshachar/jervis-lite-200m',
]

for p in paths_to_check:
    pp = pathlib.Path(p)
    if pp.exists():
        print(f"\n=== {p} ===")
        for f in sorted(pp.rglob('*')):
            if f.is_file():
                size = f.stat().st_size / (1024*1024)
                rel = f.relative_to(pp)
                print(f"  {rel}: {size:.1f} MB")
    else:
        print(f"\n=== {p} === NOT FOUND")

# Check local repo
print("\n=== Local 200M repo ===")
for f in ['data/sft.jsonl', 'data/jervis_cmd_merged.jsonl']:
    pp = pathlib.Path(f)
    if pp.exists():
        lines = sum(1 for _ in open(pp, encoding='utf-8'))
        print(f"  {f}: {lines} lines")
