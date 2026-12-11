import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

OUT_FIGS = os.path.join(SCRIPT_DIR, "output", "figures")
OUT_TABLES = os.path.join(SCRIPT_DIR, "output", "tables")
os.makedirs(OUT_FIGS, exist_ok=True)

# Set IEEE Publication aesthetic
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'figure.titlesize': 13,
    'figure.dpi': 300
})

# ==========================================
# 1. FIGURE 1: CONFUSION MATRIX HEATMAP
# ==========================================
print("Generating Figure 1: Confusion Matrix Heatmap...")
df_cm = pd.read_csv(os.path.join(OUT_TABLES, "confusion_matrix.csv"), index_col=0)
cm_array = df_cm.to_numpy() # Rows: Predicted, Cols: Actual

# Format labels with Count and Percentage
total_samples = cm_array.sum()
cm_labels = [
    [f"TP: {cm_array[0,0]}\n({(cm_array[0,0]/total_samples)*100:.1f}%)", f"FP: {cm_array[0,1]}\n({(cm_array[0,1]/total_samples)*100:.1f}%)"],
    [f"FN: {cm_array[1,0]}\n({(cm_array[1,0]/total_samples)*100:.1f}%)", f"TN: {cm_array[1,1]}\n({(cm_array[1,1]/total_samples)*100:.1f}%)"]
]

plt.figure(figsize=(5.5, 4.5))
sns.heatmap(cm_array, annot=cm_labels, fmt="", cmap="Blues", cbar=True,
            xticklabels=["Actual: Present", "Actual: Absent"],
            yticklabels=["Pred: Present", "Pred: Absent"])
plt.title("Biometric Verification Confusion Matrix ($\\tau = 0.50$)", fontweight='bold', pad=12)
plt.ylabel("System Decision", fontweight='bold')
plt.xlabel("Ground Truth State", fontweight='bold')
plt.tight_layout()

fig1_png = os.path.join(OUT_FIGS, "fig1_confusion_matrix.png")
fig1_pdf = os.path.join(OUT_FIGS, "fig1_confusion_matrix.pdf")
plt.savefig(fig1_png, dpi=300)
plt.savefig(fig1_pdf)
plt.close()
print("  Saved:", fig1_png)

# ==========================================
# 2. FIGURE 2: ROC & FAR vs FRR CURVE
# ==========================================
print("Generating Figure 2: ROC & Threshold Sweep Curve...")
df_roc = pd.read_csv(os.path.join(OUT_TABLES, "roc_curve_data.csv"))

plt.figure(figsize=(6.5, 4.5))
plt.plot(df_roc['Threshold'], df_roc['FAR'] * 100, label='FAR (False Acceptance Rate)', color='#D9534F', linewidth=2.2, linestyle='--')
plt.plot(df_roc['Threshold'], df_roc['FRR'] * 100, label='FRR (False Rejection Rate)', color='#0275D8', linewidth=2.2)
plt.plot(df_roc['Threshold'], df_roc['Accuracy'] * 100, label='Overall Accuracy (%)', color='#5CB85C', linewidth=2.2)

# Mark the chosen production threshold tau = 0.50
plt.axvline(x=0.50, color='#333333', linestyle=':', label='Operating Point ($\\tau = 0.50$)')
plt.scatter([0.50], [99.53], color='#5CB85C', s=60, zorder=5)

plt.title("Biometric Error Trade-off vs. Cosine Similarity Threshold", fontweight='bold', pad=12)
plt.xlabel("Cosine Similarity Matching Threshold ($\\tau$)", fontweight='bold')
plt.ylabel("Rate Percentage (%)", fontweight='bold')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(loc='center right', frameon=True)
plt.ylim(-2, 105)
plt.tight_layout()

fig2_png = os.path.join(OUT_FIGS, "fig2_roc_threshold_tradeoff.png")
fig2_pdf = os.path.join(OUT_FIGS, "fig2_roc_threshold_tradeoff.pdf")
plt.savefig(fig2_png, dpi=300)
plt.savefig(fig2_pdf)
plt.close()
print("  Saved:", fig2_png)

# ==========================================
# 3. FIGURE 3: PIPELINE LATENCY STACKED BAR
# ==========================================
print("Generating Figure 3: Latency Scalability Stacked Bar Chart...")
df_lat = pd.read_csv(os.path.join(OUT_TABLES, "latency_breakdown.csv"))

faces = df_lat['Faces_In_Shot'].astype(str)
t_detect = df_lat['Detection_Time_ms'] / 1000.0
t_embed = df_lat['Embedding_Time_ms'] / 1000.0
t_decode = df_lat['Server_Decode_ms'] / 1000.0
t_client = df_lat['Client_Compress_ms'] / 1000.0

plt.figure(figsize=(7, 4.5))
bar_width = 0.55
p1 = plt.bar(faces, t_client, bar_width, label='Client Compression', color='#F0AD4E')
p2 = plt.bar(faces, t_decode, bar_width, bottom=t_client, label='Server JPEG Decode', color='#5BC0DE')
p3 = plt.bar(faces, t_detect, bar_width, bottom=t_client+t_decode, label='InsightFace Detection', color='#0275D8')
p4 = plt.bar(faces, t_embed, bar_width, bottom=t_client+t_decode+t_detect, label='ArcFace Embedding & Match', color='#5CB85C')

plt.title("Pipeline Latency Breakdown across Classroom Face Densities", fontweight='bold', pad=12)
plt.xlabel("Number of Faces Detected in Single Classroom Frame ($N$)", fontweight='bold')
plt.ylabel("Processing Duration (seconds)", fontweight='bold')
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.legend(loc='upper left', frameon=True)
plt.tight_layout()

fig3_png = os.path.join(OUT_FIGS, "fig3_latency_breakdown.png")
fig3_pdf = os.path.join(OUT_FIGS, "fig3_latency_breakdown.pdf")
plt.savefig(fig3_png, dpi=300)
plt.savefig(fig3_pdf)
plt.close()
print("  Saved:", fig3_png)

# ==========================================
# 4. FIGURE 4: COMPARATIVE OPERATIONAL IMPACT
# ==========================================
print("Generating Figure 4: Operational Attendance Time Comparison...")
methods = [
    "Traditional Manual\nRoll Call (Paper)",
    "Single Fingerprint /\nRFID Reader Queue",
    "HSFAS Automated\nClassroom Shot"
]
times_min = [
    (66 * 7.5) / 60.0,   # ~8.25 min for 66 students
    (66 * 4.5) / 60.0,   # ~4.95 min queuing 1-by-1
    74.8 / 60.0          # 1.25 min total
]
colors = ['#D9534F', '#F0AD4E', '#5CB85C']

plt.figure(figsize=(6.5, 4.5))
bars = plt.bar(methods, times_min, width=0.48, color=colors, edgecolor='#333333', linewidth=1)

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.2, f"{yval:.2f} min", ha='center', va='bottom', fontweight='bold', fontsize=10)

plt.title("Attendance Acquisition Duration for 66-Student Lecture", fontweight='bold', pad=12)
plt.ylabel("Total Lecture Time Consumed (minutes)", fontweight='bold')
plt.ylim(0, 10.5)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()

fig4_png = os.path.join(OUT_FIGS, "fig4_attendance_time_comparison.png")
fig4_pdf = os.path.join(OUT_FIGS, "fig4_attendance_time_comparison.pdf")
plt.savefig(fig4_png, dpi=300)
plt.savefig(fig4_pdf)
plt.close()
print("  Saved:", fig4_png)

print("\nALL 4 PUBLICATION-READY FIGURES SUCCESSFULLY GENERATED!")
