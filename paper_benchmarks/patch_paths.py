import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
import glob
import os

scripts = ["benchmark_latency.py", "benchmark_bandwidth.py"]
dir_path = r"SCRIPT_DIR"

for s in scripts:
    p = os.path.join(dir_path, s)
    with open(p, "r", encoding="utf-8") as f:
        content = f.read()
    
    # Replace hardcoded file path
    lines = content.splitlines()
    new_lines = []
    for line in lines:
        if 'img_path = r"C:\\Hackathon\\-Face-Recognition-SDK-backend\\media\\attendance_results\\' in line:
            new_lines.append('results_dir = r"C:\\Hackathon\\-Face-Recognition-SDK-backend\\media\\attendance_results"')
            new_lines.append('import glob')
            new_lines.append('img_list = glob.glob(os.path.join(results_dir, "*.jpg"))')
            new_lines.append('img_path = img_list[0] if img_list else None')
        else:
            new_lines.append(line)
            
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(new_lines))
    print(f"Patched {s}")
