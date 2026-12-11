import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
import os
import cv2
import numpy as np
import pandas as pd

OUT_TABLES = os.path.join(SCRIPT_DIR, "output", "tables")
os.makedirs(OUT_TABLES, exist_ok=True)

results_dir = os.path.join(BASE_DIR, "media", "attendance_results")
import glob
img_list = glob.glob(os.path.join(results_dir, "*.jpg"))
img_path = img_list[0] if img_list else None
base_img = cv2.imread(img_path)

# Simulate 3 tiers of images
resolutions = [
    ("Raw 4K Camera Capture", 4000, 3000, 95),
    ("Standard 1080p (FHD)", 1920, 1440, 85),
    ("HSFAS Optimized (1280px)", 1280, 960, 80)
]

records = []
base_size_kb = None

for name, w, h, q in resolutions:
    resized = cv2.resize(base_img, (w, h))
    success, enc = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, q])
    size_bytes = len(enc)
    size_kb = size_bytes / 1024.0
    size_mb = size_kb / 1024.0
    
    if base_size_kb is None:
        base_size_kb = size_kb
        reduction_pct = 0.0
    else:
        reduction_pct = ((base_size_kb - size_kb) / base_size_kb) * 100.0
        
    # Uncompressed in-memory buffer: width * height * 3 (BGR)
    raw_ram_mb = (w * h * 3) / (1024.0 * 1024.0)
    
    # Upload times across 3 network speeds (in seconds):
    # 2 Mbps (Weak 4G), 10 Mbps (Normal 4G), 50 Mbps (Campus Wi-Fi)
    t_2mbps = (size_bytes * 8) / (2 * 1_000_000)
    t_10mbps = (size_bytes * 8) / (10 * 1_000_000)
    t_50mbps = (size_bytes * 8) / (50 * 1_000_000)
    
    records.append({
        "Configuration": name,
        "Resolution": f"{w} x {h}",
        "Payload_Size_KB": round(size_kb, 1),
        "Payload_Size_MB": round(size_mb, 2),
        "Bandwidth_Savings_Pct": round(reduction_pct, 1),
        "Decoded_RAM_MB": round(raw_ram_mb, 2),
        "Upload_Time_2Mbps_s": round(t_2mbps, 2),
        "Upload_Time_10Mbps_s": round(t_10mbps, 2),
        "Upload_Time_50Mbps_s": round(t_50mbps, 2)
    })

df_bw = pd.DataFrame(records)
bw_csv = os.path.join(OUT_TABLES, "bandwidth_optimization.csv")
df_bw.to_csv(bw_csv, index=False)
print("Saved Bandwidth Optimization CSV to:", bw_csv)

# Format LaTeX Table
bw_latex = [
    "\\begin{table}[htbp]",
    "\\centering",
    "\\caption{Client-Side Image Optimization and Bandwidth Reduction Analysis}",
    "\\label{tab:bandwidth_optimization}",
    "\\begin{tabular}{lcccccc}",
    "\\hline",
    "\\textbf{Capture Tier} & \\textbf{Resolution} & \\textbf{Size (KB)} & \\textbf{Savings} & \\textbf{RAM (MB)} & \\textbf{Upload (10M)} & \\textbf{Upload (50M)} \\\\",
    "\\hline"
]
for r in records:
    savings_str = f"{r['Bandwidth_Savings_Pct']}\\%" if r['Bandwidth_Savings_Pct'] > 0 else "Baseline"
    bw_latex.append(f"{r['Configuration']} & {r['Resolution']} & {r['Payload_Size_KB']} & {savings_str} & {r['Decoded_RAM_MB']} & {r['Upload_Time_10Mbps_s']} s & {r['Upload_Time_50Mbps_s']} s \\\\")
bw_latex.extend([
    "\\hline",
    "\\end{tabular}",
    "\\end{table}"
])
bw_tex_path = os.path.join(OUT_TABLES, "table_bandwidth_optimization.tex")
with open(bw_tex_path, "w", encoding="utf-8") as f:
    f.write("\n".join(bw_latex))
print("Saved Bandwidth LaTeX table to:", bw_tex_path)

print("\n--- BANDWIDTH & OPTIMIZATION RESULTS ---")
print(df_bw.to_string(index=False))