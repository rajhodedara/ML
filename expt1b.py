import pandas as pd

df  = pd.read_csv('healthcare_urine_test_100 - healthcare_urine_test_100.csv')
print(df)

print(df.head(10))

print(df.info())

print(df['pH'])

print(df.iloc[[9]])

print(df[df['Age']>25])

print(df[(df['Age']>25) & (df['Diagnosis'].isin(['Diabetes','Kidney Disease']))])


print(df.isnull().sum())

print(df[df['Age'].isnull()])

df = df.dropna(subset="Age")

print(df[1:13])