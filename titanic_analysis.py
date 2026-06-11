import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create charts folder if it doesn't exist
if not os.path.exists("charts"):
    os.makedirs("charts")

# ------------------------------
# LOAD DATASET
# ------------------------------
df = pd.read_csv("titanic.csv")

print("\n========== FIRST 5 ROWS ==========")
print(df.head())

print("\n========== DATASET INFO ==========")
print(df.info())

print("\n========== DATA TYPES ==========")
print(df.dtypes)

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

# ------------------------------
# MISSING VALUES HEATMAP
# ------------------------------
plt.figure(figsize=(10, 5))
sns.heatmap(df.isnull(), cbar=False, yticklabels=False)
plt.title("Missing Values Heatmap")
plt.savefig("charts/missing_values_heatmap.png")
plt.close()

# ------------------------------
# SURVIVAL COUNT
# ------------------------------
plt.figure(figsize=(6, 4))
sns.countplot(x="Survived", data=df)
plt.title("Survival Count")
plt.xlabel("Survived")
plt.ylabel("Count")
plt.savefig("charts/survival_count.png")
plt.close()

# ------------------------------
# SURVIVAL BY GENDER
# ------------------------------
gender_survival = df.groupby("Sex")["Survived"].mean()

print("\n========== SURVIVAL BY GENDER ==========")
print(gender_survival)

plt.figure(figsize=(6, 4))
sns.barplot(
    x=gender_survival.index,
    y=gender_survival.values
)
plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate")
plt.savefig("charts/survival_by_gender.png")
plt.close()

# ------------------------------
# SURVIVAL BY PASSENGER CLASS
# ------------------------------
class_survival = df.groupby("Pclass")["Survived"].mean()

print("\n========== SURVIVAL BY PASSENGER CLASS ==========")
print(class_survival)

plt.figure(figsize=(6, 4))
sns.barplot(
    x=class_survival.index,
    y=class_survival.values
)
plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")
plt.savefig("charts/survival_by_class.png")
plt.close()

# ------------------------------
# AGE BUCKETS
# ------------------------------
bins = [0, 12, 18, 35, 60, 100]
labels = [
    "Child",
    "Teen",
    "Young Adult",
    "Adult",
    "Senior"
]

df["Age_Group"] = pd.cut(
    df["Age"],
    bins=bins,
    labels=labels
)

# ------------------------------
# SURVIVAL BY AGE GROUP
# ------------------------------
age_survival = df.groupby("Age_Group")["Survived"].mean()

print("\n========== SURVIVAL BY AGE GROUP ==========")
print(age_survival)

plt.figure(figsize=(8, 4))
sns.barplot(
    x=age_survival.index,
    y=age_survival.values
)
plt.title("Survival Rate by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Survival Rate")
plt.savefig("charts/survival_by_age_group.png")
plt.close()

# ------------------------------
# AGE DISTRIBUTION
# ------------------------------
plt.figure(figsize=(8, 5))
sns.histplot(
    df["Age"].dropna(),
    bins=20,
    kde=True
)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.savefig("charts/age_distribution.png")
plt.close()

# ------------------------------
# BOXPLOT
# ------------------------------
plt.figure(figsize=(6, 5))
sns.boxplot(
    x="Survived",
    y="Age",
    data=df
)
plt.title("Age Distribution by Survival")
plt.savefig("charts/age_boxplot.png")
plt.close()

# ------------------------------
# VIOLIN PLOT
# ------------------------------
plt.figure(figsize=(6, 5))
sns.violinplot(
    x="Survived",
    y="Age",
    data=df
)
plt.title("Violin Plot: Age vs Survival")
plt.savefig("charts/age_violinplot.png")
plt.close()

print("\n========== ANALYSIS COMPLETED ==========")
print("All charts have been saved in the 'charts' folder.")