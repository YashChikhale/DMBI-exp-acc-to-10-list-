# ...existing code...
import math
import itertools
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# PARAMETERS (adjust as needed)
csv_path = r"C:\Users\Yash Chikhale\OneDrive\Desktop\DMBI\archive (2)\diabetes.csv"
min_support = 0.12        # relative minimum support (0..1)
min_confidence = 0.6      # minimum confidence for rules
min_lift = 1.2            # minimum lift threshold for "strong" rules

# Load data
df = pd.read_csv(csv_path)
print("Loaded:", csv_path, "shape:", df.shape)

# --- Preprocess numeric columns into categorical bins (Low/Med/High) ---
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
binarize_cols = []
binned_cols = []

for col in numeric_cols:
    nunique = df[col].nunique(dropna=True)
    if nunique <= 2:
        df[col] = df[col].astype(str)
        binarize_cols.append(col)
    else:
        try:
            df[col + "_bin"] = pd.qcut(df[col].rank(method="first"), q=3, labels=["Low", "Med", "High"])
        except Exception:
            df[col + "_bin"] = pd.cut(df[col], bins=3, labels=["Low", "Med", "High"])
        binned_cols.append(col + "_bin")

# --- Build transactions (set of item strings per row) ---
transactions = []
all_items = set()
for _, row in df.iterrows():
    items = set()
    for col in binarize_cols:
        val = str(row[col])
        item = f"{col}={val}"
        items.add(item)
        all_items.add(item)
    for col in binned_cols:
        val = row[col]
        if pd.isna(val):
            continue
        item = f"{col}={val}"
        items.add(item)
        all_items.add(item)
    transactions.append(items)

n_transactions = len(transactions)
print("Transactions:", n_transactions, "Unique items:", len(all_items))

# support counting helper
def support_count(itemset, transactions):
    cnt = 0
    for t in transactions:
        if itemset.issubset(t):
            cnt += 1
    return cnt

min_count = math.ceil(min_support * n_transactions)
print("Min support count (absolute):", min_count)

# Frequent 1-itemsets
item_counts = {}
for item in all_items:
    key = frozenset([item])
    item_counts[key] = support_count(set([item]), transactions)
L1 = {it:cnt for it, cnt in item_counts.items() if cnt >= min_count}
print("Frequent 1-itemsets:", len(L1))

# Apriori candidate generation
def apriori_gen(Lk_minus_1):
    candidates = set()
    L_items = list(Lk_minus_1.keys())
    if not L_items:
        return candidates
    k = len(next(iter(L_items))) + 1
    for i in range(len(L_items)):
        for j in range(i+1, len(L_items)):
            a = set(L_items[i])
            b = set(L_items[j])
            union = a | b
            if len(union) == k:
                ok = True
                for subset in itertools.combinations(union, k-1):
                    if frozenset(subset) not in Lk_minus_1:
                        ok = False
                        break
                if ok:
                    candidates.add(frozenset(union))
    return candidates

# Generate all frequent itemsets
L = dict(L1)
current_L = dict(L1)
k = 2
while current_L:
    Ck = apriori_gen(current_L)
    if not Ck:
        break
    Ck_counts = {}
    for c in Ck:
        Ck_counts[c] = support_count(set(c), transactions)
    Lk = {c:cnt for c,cnt in Ck_counts.items() if cnt >= min_count}
    if not Lk:
        break
    L.update(Lk)
    current_L = Lk
    print(f"Found {len(Lk)} frequent {k}-itemsets")
    k += 1

print("Total frequent itemsets found:", len(L))

# Convert frequent itemsets to DataFrame
fi_rows = []
for itemset, cnt in sorted(L.items(), key=lambda x: (-len(x[0]), -x[1])):
    fi_rows.append({
        "itemset": frozenset(itemset),
        "support_count": cnt,
        "support": cnt / n_transactions,
        "length": len(itemset),
        "readable": ", ".join(sorted(itemset))
    })
freq_itemsets = pd.DataFrame(fi_rows)
freq_itemsets = freq_itemsets.sort_values(["support", "length"], ascending=[False, False]).reset_index(drop=True)

# Print top 10 frequent itemsets (readable)
print("\nTop 10 Frequent Itemsets by Support:")
top10_print = freq_itemsets.head(10)[["readable", "support"]].copy()
top10_print["support"] = top10_print["support"].round(3)
for i, row in top10_print.iterrows():
    print(f"{i+1:2d}. {row['readable']}  —  support={row['support']:.3f}")

# --- Generate association rules from frequent itemsets ---
rules = []
support_map = {itemset:count / n_transactions for itemset, count in L.items()}
for itemset in list(L.keys()):
    if len(itemset) < 2:
        continue
    itemset_support = support_map[itemset]
    items = list(itemset)
    for r in range(1, len(items)):
        for antecedent in itertools.combinations(items, r):
            antecedent = frozenset(antecedent)
            consequent = itemset - antecedent
            antecedent_support = support_map.get(antecedent, 0)
            consequent_support = support_map.get(consequent, 0)
            if antecedent_support == 0:
                continue
            confidence = itemset_support / antecedent_support
            lift = confidence / consequent_support if consequent_support > 0 else float("nan")
            rules.append({
                "antecedents": antecedent,
                "consequents": consequent,
                "support": itemset_support,
                "confidence": confidence,
                "lift": lift,
                "support_count": L[itemset],
                "antecedent_readable": ", ".join(sorted(antecedent)),
                "consequent_readable": ", ".join(sorted(consequent))
            })

rules_df = pd.DataFrame(rules)
if not rules_df.empty:
    rules_df = rules_df.sort_values(["confidence", "lift", "support"], ascending=[False, False, False]).reset_index(drop=True)

# Filter strong rules
strong_rules = rules_df[(rules_df["confidence"] >= min_confidence) & (rules_df["lift"] >= min_lift)].copy()
print("\nStrong Rules Found:", strong_rules.shape)
if not strong_rules.empty:
    strong_preview = strong_rules[["antecedent_readable", "consequent_readable", "support", "confidence", "lift"]].head(10).copy()
    strong_preview[["support", "confidence", "lift"]] = strong_preview[["support", "confidence", "lift"]].round(3)
    print("\nTop strong rules (up to 10):")
    for i, row in strong_preview.iterrows():
        print(f"{i+1:2d}. IF [{row['antecedent_readable']}] => THEN [{row['consequent_readable']}] (support={row['support']}, confidence={row['confidence']}, lift={row['lift']})")
else:
    print("No strong rules meeting thresholds were found.")

# Save outputs
freq_itemsets.to_csv("frequent_itemsets_diabetes_pureapriori.csv", index=False)
rules_df.to_csv("association_rules_diabetes_pureapriori.csv", index=False)
print("\nSaved frequent_itemsets_diabetes_pureapriori.csv and association_rules_diabetes_pureapriori.csv")

# --- Plot Top-10 frequent itemsets (horizontal bar + heatmap) ---
top_n = 10
top10 = freq_itemsets.head(top_n).copy()
top10["label"] = top10["itemset"].apply(lambda x: "{" + ", ".join(sorted(x)) + "}")
top10 = top10.iloc[::-1]  # reverse order for horizontal bar

fig, ax = plt.subplots(figsize=(10, 6))
norm = plt.Normalize(vmin=top10["support"].min(), vmax=top10["support"].max())
cmap = plt.cm.YlGnBu_r
bars = ax.barh(top10["label"], top10["support"], color=cmap(norm(top10["support"])))
ax.set_title(f"Top {top_n} Frequent Itemsets by Support")
ax.set_xlabel("support")
for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.002, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=9)

# create ScalarMappable and attach colorbar to the same axes
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array(top10["support"].values)  # ensure mappable has data
cbar = fig.colorbar(sm, ax=ax, orientation="vertical")
cbar.set_label("support")

plt.tight_layout()
fig.savefig("top10_frequent_itemsets.png", dpi=150, bbox_inches="tight")
plt.show()

plt.figure(figsize=(10, 6))
support_matrix = np.array(top10["support"]).reshape(-1, 1)
ax2 = sns.heatmap(support_matrix, annot=np.round(top10["support"].values, 3).reshape(-1, 1), fmt=".3f",
                 yticklabels=top10["label"], cmap="YlGnBu_r", cbar=True)
ax2.set_xticks([])
ax2.set_title(f"Top {top_n} Frequent Itemsets (support heatmap)")
plt.tight_layout()
plt.savefig("top10_frequent_itemsets_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()

# end of script
# ...existing code...

# ...existing code...
import math
import itertools
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# PARAMETERS (adjust as needed)
csv_path = r"C:\Users\Yash Chikhale\OneDrive\Desktop\DMBI\archive (2)\diabetes.csv"
min_support = 0.12        # relative minimum support (0..1)
min_confidence = 0.6      # minimum confidence for rules
min_lift = 1.2            # minimum lift threshold for "strong" rules

# Load data
df = pd.read_csv(csv_path)
print("Loaded:", csv_path, "shape:", df.shape)

# --- Preprocess numeric columns into categorical bins (Low/Med/High) ---
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
binarize_cols = []
binned_cols = []

for col in numeric_cols:
    nunique = df[col].nunique(dropna=True)
    if nunique <= 2:
        df[col] = df[col].astype(str)
        binarize_cols.append(col)
    else:
        try:
            df[col + "_bin"] = pd.qcut(df[col].rank(method="first"), q=3, labels=["Low", "Med", "High"])
        except Exception:
            df[col + "_bin"] = pd.cut(df[col], bins=3, labels=["Low", "Med", "High"])
        binned_cols.append(col + "_bin")

# --- Build transactions (set of item strings per row) ---
transactions = []
all_items = set()
for _, row in df.iterrows():
    items = set()
    for col in binarize_cols:
        val = str(row[col])
        item = f"{col}={val}"
        items.add(item)
        all_items.add(item)
    for col in binned_cols:
        val = row[col]
        if pd.isna(val):
            continue
        item = f"{col}={val}"
        items.add(item)
        all_items.add(item)
    transactions.append(items)

n_transactions = len(transactions)
print("Transactions:", n_transactions, "Unique items:", len(all_items))

# support counting helper
def support_count(itemset, transactions):
    cnt = 0
    for t in transactions:
        if itemset.issubset(t):
            cnt += 1
    return cnt

min_count = math.ceil(min_support * n_transactions)
print("Min support count (absolute):", min_count)

# Frequent 1-itemsets
item_counts = {}
for item in all_items:
    key = frozenset([item])
    item_counts[key] = support_count(set([item]), transactions)
L1 = {it:cnt for it, cnt in item_counts.items() if cnt >= min_count}
print("Frequent 1-itemsets:", len(L1))

# Apriori candidate generation
def apriori_gen(Lk_minus_1):
    candidates = set()
    L_items = list(Lk_minus_1.keys())
    if not L_items:
        return candidates
    k = len(next(iter(L_items))) + 1
    for i in range(len(L_items)):
        for j in range(i+1, len(L_items)):
            a = set(L_items[i])
            b = set(L_items[j])
            union = a | b
            if len(union) == k:
                ok = True
                for subset in itertools.combinations(union, k-1):
                    if frozenset(subset) not in Lk_minus_1:
                        ok = False
                        break
                if ok:
                    candidates.add(frozenset(union))
    return candidates

# Generate all frequent itemsets
L = dict(L1)
current_L = dict(L1)
k = 2
while current_L:
    Ck = apriori_gen(current_L)
    if not Ck:
        break
    Ck_counts = {}
    for c in Ck:
        Ck_counts[c] = support_count(set(c), transactions)
    Lk = {c:cnt for c,cnt in Ck_counts.items() if cnt >= min_count}
    if not Lk:
        break
    L.update(Lk)
    current_L = Lk
    print(f"Found {len(Lk)} frequent {k}-itemsets")
    k += 1

print("Total frequent itemsets found:", len(L))

# Convert frequent itemsets to DataFrame
fi_rows = []
for itemset, cnt in sorted(L.items(), key=lambda x: (-len(x[0]), -x[1])):
    fi_rows.append({
        "itemset": frozenset(itemset),
        "support_count": cnt,
        "support": cnt / n_transactions,
        "length": len(itemset),
        "readable": ", ".join(sorted(itemset))
    })
freq_itemsets = pd.DataFrame(fi_rows)
freq_itemsets = freq_itemsets.sort_values(["support", "length"], ascending=[False, False]).reset_index(drop=True)

# Print top 10 frequent itemsets (readable)
print("\nTop 10 Frequent Itemsets by Support:")
top10_print = freq_itemsets.head(10)[["readable", "support"]].copy()
top10_print["support"] = top10_print["support"].round(3)
for i, row in top10_print.iterrows():
    print(f"{i+1:2d}. {row['readable']}  —  support={row['support']:.3f}")

# --- Generate association rules from frequent itemsets ---
rules = []
support_map = {itemset:count / n_transactions for itemset, count in L.items()}
for itemset in list(L.keys()):
    if len(itemset) < 2:
        continue
    itemset_support = support_map[itemset]
    items = list(itemset)
    for r in range(1, len(items)):
        for antecedent in itertools.combinations(items, r):
            antecedent = frozenset(antecedent)
            consequent = itemset - antecedent
            antecedent_support = support_map.get(antecedent, 0)
            consequent_support = support_map.get(consequent, 0)
            if antecedent_support == 0:
                continue
            confidence = itemset_support / antecedent_support
            lift = confidence / consequent_support if consequent_support > 0 else float("nan")
            rules.append({
                "antecedents": antecedent,
                "consequents": consequent,
                "support": itemset_support,
                "confidence": confidence,
                "lift": lift,
                "support_count": L[itemset],
                "antecedent_readable": ", ".join(sorted(antecedent)),
                "consequent_readable": ", ".join(sorted(consequent))
            })

rules_df = pd.DataFrame(rules)
if not rules_df.empty:
    rules_df = rules_df.sort_values(["confidence", "lift", "support"], ascending=[False, False, False]).reset_index(drop=True)

# Filter strong rules
strong_rules = rules_df[(rules_df["confidence"] >= min_confidence) & (rules_df["lift"] >= min_lift)].copy()
print("\nStrong Rules Found:", strong_rules.shape)
if not strong_rules.empty:
    strong_preview = strong_rules[["antecedent_readable", "consequent_readable", "support", "confidence", "lift"]].head(10).copy()
    strong_preview[["support", "confidence", "lift"]] = strong_preview[["support", "confidence", "lift"]].round(3)
    print("\nTop strong rules (up to 10):")
    for i, row in strong_preview.iterrows():
        print(f"{i+1:2d}. IF [{row['antecedent_readable']}] => THEN [{row['consequent_readable']}] (support={row['support']}, confidence={row['confidence']}, lift={row['lift']})")
else:
    print("No strong rules meeting thresholds were found.")

# Save outputs
freq_itemsets.to_csv("frequent_itemsets_diabetes_pureapriori.csv", index=False)
rules_df.to_csv("association_rules_diabetes_pureapriori.csv", index=False)
print("\nSaved frequent_itemsets_diabetes_pureapriori.csv and association_rules_diabetes_pureapriori.csv")

# --- Plot Top-10 frequent itemsets (horizontal bar + heatmap) ---
top_n = 10
top10 = freq_itemsets.head(top_n).copy()
top10["label"] = top10["itemset"].apply(lambda x: "{" + ", ".join(sorted(x)) + "}")
top10 = top10.iloc[::-1]  # reverse order for horizontal bar

fig, ax = plt.subplots(figsize=(10, 6))
norm = plt.Normalize(vmin=top10["support"].min(), vmax=top10["support"].max())
cmap = plt.cm.YlGnBu_r
bars = ax.barh(top10["label"], top10["support"], color=cmap(norm(top10["support"])))
ax.set_title(f"Top {top_n} Frequent Itemsets by Support")
ax.set_xlabel("support")
for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.002, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=9)

# create ScalarMappable and attach colorbar to the same axes
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array(top10["support"].values)  # ensure mappable has data
cbar = fig.colorbar(sm, ax=ax, orientation="vertical")
cbar.set_label("support")

plt.tight_layout()
fig.savefig("top10_frequent_itemsets.png", dpi=150, bbox_inches="tight")
plt.show()

plt.figure(figsize=(10, 6))
support_matrix = np.array(top10["support"]).reshape(-1, 1)
ax2 = sns.heatmap(support_matrix, annot=np.round(top10["support"].values, 3).reshape(-1, 1), fmt=".3f",
                 yticklabels=top10["label"], cmap="YlGnBu_r", cbar=True)
ax2.set_xticks([])
ax2.set_title(f"Top {top_n} Frequent Itemsets (support heatmap)")
plt.tight_layout()
plt.savefig("top10_frequent_itemsets_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()

# end of script
# ...existing code...