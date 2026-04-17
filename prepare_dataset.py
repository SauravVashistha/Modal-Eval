import pandas as pd

# Read the CSV file
df = pd.read_csv('student-mat.csv')

print(f"Original dataset shape: {df.shape}")
print(f"\nOriginal columns: {list(df.columns)}")

# Add classification columns based on G3 (final grade)
# Binary Classification: Pass/Fail (threshold: 10)
df['Pass_Fail'] = df['G3'].apply(lambda x: 'Pass' if x >= 10 else 'Fail')

# Multi-class Classification: Grade Categories
def categorize_grade(grade):
    if grade >= 16:
        return 'Excellent'
    elif grade >= 13:
        return 'Good'
    elif grade >= 10:
        return 'Average'
    elif grade >= 7:
        return 'Below_Average'
    else:
        return 'Poor'

df['Grade_Category'] = df['G3'].apply(categorize_grade)

# Optional: Add classification for G1 and G2 as well
df['G1_Pass_Fail'] = df['G1'].apply(lambda x: 'Pass' if x >= 10 else 'Fail')
df['G2_Pass_Fail'] = df['G2'].apply(lambda x: 'Pass' if x >= 10 else 'Fail')

# Save the enhanced dataset
output_file = 'student-mat-enhanced.csv'
df.to_csv(output_file, index=False)

print(f"\n✓ Enhanced dataset saved as: {output_file}")
print(f"New dataset shape: {df.shape}")
print(f"\nNew columns added:")
print("  - Pass_Fail: Binary classification (Pass/Fail based on G3 >= 10)")
print("  - Grade_Category: Multi-class classification (Excellent/Good/Average/Below_Average/Poor)")
print("  - G1_Pass_Fail: Binary classification based on G1")
print("  - G2_Pass_Fail: Binary classification based on G2")

print(f"\n📊 Distribution of Pass_Fail:")
print(df['Pass_Fail'].value_counts())

print(f"\n📊 Distribution of Grade_Category:")
print(df['Grade_Category'].value_counts())

print("\n" + "="*60)
print("NOW YOU CAN USE THIS DATASET FOR:")
print("="*60)
print("\n🔢 REGRESSION TASKS:")
print("  - Target: G3 (predict exact final grade 0-20)")
print("  - Target: G1 or G2 (predict period grades)")
print("\n🏷️  CLASSIFICATION TASKS:")
print("  - Target: Pass_Fail (binary: Pass/Fail)")
print("  - Target: Grade_Category (multi-class: 5 categories)")
print("  - Target: G1_Pass_Fail or G2_Pass_Fail")
print("="*60)
