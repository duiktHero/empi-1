import subprocess, sys, os

files = [
    "LR_1_task_1.py",
    "LR_1_task_2.py",
    "LR_1_task_3.py",
    "LR_1_task_4.py",
    "LR_1_task_5.py",
    "LR_1_task_6.py",
]

for f in files:
    print("\n=== Running", f, "===")
    cmd = [sys.executable, f]
    if f == "LR_1_task_2.py":
        cmd += ["--variant-file", "data/variant_01.txt"]
    subprocess.run(cmd, check=True)
print("\nAll tasks finished. See outputs/ folder.")