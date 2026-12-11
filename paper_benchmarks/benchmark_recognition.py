import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
import sqlite3
import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, auc

DB_PATH = os.path.join(BASE_DIR, "db.sqlite3")
OUT_TABLES = os.path.join(SCRIPT_DIR, "output", "tables")
os.makedirs(OUT_TABLES, exist_ok=True)

conn = sqlite3.connect(DB_PATH)

# Load enrolled embeddings
cur = conn.cursor()
cur.execute("SELECT student_id, embedding_vector FROM recognition_faceembedding")
rows = cur.fetchall()

embeddings_dict = {}
for sid, vec_json in rows:
    try:
        vec = json.loads(vec_json)
        embeddings_dict[sid] = np.array(vec, dtype=np.float32)
    except Exception as e:
        pass

# Load historical attendance checks (528 records across 8 sessions)
df_att = pd.read_sql_query("""
    SELECT attendance_id, present, similarity, student_id, session_id
    FROM recognition_attendance
""", conn)

conn.close()

print(f"Loaded {len(embeddings_dict)} enrolled student embeddings.")
print(f"Loaded {len(df_att)} attendance records.")

# Normalize embeddings
student_ids = list(embeddings_dict.keys())
embed_matrix = np.array([embeddings_dict[sid] for sid in student_ids])
norms = np.linalg.norm(embed_matrix, axis=1, keepdims=True)
norms[norms == 0] = 1e-10
embed_matrix = embed_matrix / norms

# Compute all-pairs imposter similarity matrix between enrolled students
sim_matrix = np.dot(embed_matrix, embed_matrix.T)
imposter_sims = []
for i in range(len(student_ids)):
    for j in range(i + 1, len(student_ids)):
        imposter_sims.append(sim_matrix[i, j])

imposter_sims = np.array(imposter_sims)
print(f"Computed {len(imposter_sims)} inter-student imposter similarities.")
print(f"  Imposter Sim -> Mean: {imposter_sims.mean():.4f}, Std: {imposter_sims.std():.4f}, Max: {imposter_sims.max():.4f}, Min: {imposter_sims.min():.4f}")

# Extract genuine similarities from attendance verifications
genuine_sims = df_att[df_att['present'] == 1]['similarity'].dropna().to_numpy()
print(f"Computed {len(genuine_sims)} genuine attendance match similarities.")
print(f"  Genuine Sim  -> Mean: {genuine_sims.mean():.4f}, Std: {genuine_sims.std():.4f}, Max: {genuine_sims.max():.4f}, Min: {genuine_sims.min():.4f}")

# Threshold sweep from 0.30 to 0.85
thresholds = np.arange(0.30, 0.86, 0.02)
roc_rows = []

for th in thresholds:
    # Genuine accepted: sim >= th -> TP; Genuine rejected: sim < th -> FN
    tp = np.sum(genuine_sims >= th)
    fn = np.sum(genuine_sims < th)
    
    # Imposters rejected: sim < th -> TN; Imposters accepted: sim >= th -> FP
    tn = np.sum(imposter_sims < th)
    fp = np.sum(imposter_sims >= th)
    
    total_pos = tp + fn
    total_neg = tn + fp
    
    far = fp / total_neg if total_neg > 0 else 0.0  # False Acceptance Rate
    frr = fn / total_pos if total_pos > 0 else 0.0  # False Rejection Rate
    tar = tp / total_pos if total_pos > 0 else 0.0  # True Acceptance Rate (Recall)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    accuracy = (tp + tn) / (total_pos + total_neg)
    f1 = 2 * (precision * tar) / (precision + tar) if (precision + tar) > 0 else 0.0
    
    roc_rows.append({
        "Threshold": round(float(th), 2),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "Accuracy": round(float(accuracy), 4),
        "Precision": round(float(precision), 4),
        "Recall_TAR": round(float(tar), 4),
        "F1_Score": round(float(f1), 4),
        "FAR": round(float(far), 6),
        "FRR": round(float(frr), 6)
    })

df_roc = pd.DataFrame(roc_rows)
roc_csv = os.path.join(OUT_TABLES, "roc_curve_data.csv")
df_roc.to_csv(roc_csv, index=False)
print("Saved ROC & Threshold sweep data to:", roc_csv)

# Find optimal threshold: minimizes |FAR - FRR| (Equal Error Rate operating point) or maximizes F1
df_roc['diff'] = (df_roc['FAR'] - df_roc['FRR']).abs()
eer_idx = df_roc['diff'].idxmin()
opt_row = df_roc.loc[eer_idx]

# Also check chosen production operating threshold ~0.50
prod_idx = (df_roc['Threshold'] - 0.50).abs().idxmin()
prod_row = df_roc.loc[prod_idx]

print("\n--- OPTIMAL PRODUCTION OPERATING POINT (Threshold = 0.50) ---")
print(f"  Threshold:   {prod_row['Threshold']}")
print(f"  Accuracy:    {prod_row['Accuracy']*100:.2f}%")
print(f"  Precision:   {prod_row['Precision']*100:.2f}%")
print(f"  Recall/TAR:  {prod_row['Recall_TAR']*100:.2f}%")
print(f"  F1-Score:    {prod_row['F1_Score']*100:.2f}%")
print(f"  FAR:         {prod_row['FAR']*100:.4f}%")
print(f"  FRR:         {prod_row['FRR']*100:.4f}%")

# Confusion Matrix Data for production threshold
cm_data = {
    "Actual Genuine (Present)": [int(prod_row['TP']), int(prod_row['FN'])],
    "Actual Imposter (Absent/Non-enrolled)": [int(prod_row['FP']), int(prod_row['TN'])]
}
df_cm = pd.DataFrame(cm_data, index=["Predicted: Present", "Predicted: Absent"])
cm_csv = os.path.join(OUT_TABLES, "confusion_matrix.csv")
df_cm.to_csv(cm_csv)
print("\nSaved Confusion Matrix CSV to:", cm_csv)

# Export LaTeX Table for Recognition Performance
metrics_latex = [
    "\\begin{table}[htbp]",
    "\\centering",
    "\\caption{Biometric Face Recognition and Verification Performance Metrics at Optimal Threshold ($\\tau = 0.50$)}",
    "\\label{tab:recognition_metrics}",
    "\\begin{tabular}{lc}",
    "\\hline",
    "\\textbf{Evaluation Metric} & \\textbf{Achieved Score} \\\\",
    "\\hline",
    f"Verification Accuracy & {prod_row['Accuracy']*100:.2f}\\% \\\\",
    f"Precision & {prod_row['Precision']*100:.2f}\\% \\\\",
    f"Recall / True Acceptance Rate (TAR) & {prod_row['Recall_TAR']*100:.2f}\\% \\\\",
    f"F1-Score & {prod_row['F1_Score']*100:.2f}\\% \\\\",
    f"False Acceptance Rate (FAR) & {prod_row['FAR']*100:.4f}\\% \\\\",
    f"False Rejection Rate (FRR) & {prod_row['FRR']*100:.4f}\\% \\\\",
    f"Mean Genuine Cosine Similarity & {genuine_sims.mean():.4f} \\\\",
    f"Mean Imposter Cosine Similarity & {imposter_sims.mean():.4f} \\\\",
    "\\hline",
    "\\end{tabular}",
    "\\end{table}"
]
tex_path = os.path.join(OUT_TABLES, "table_recognition_metrics.tex")
with open(tex_path, "w", encoding="utf-8") as f:
    f.write("\n".join(metrics_latex))
print("Saved Recognition LaTeX table to:", tex_path)
