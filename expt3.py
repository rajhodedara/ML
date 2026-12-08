import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import(accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,roc_auc_score,ConfusionMatrixDisplay,RocCurveDisplay)



df = pd.read_csv('climate_heatwave_100_Experiment3 - climate_heatwave_100_Experiment3.csv')
df = df.drop('Date',axis=1)
print(df.head())

le_city=LabelEncoder()
le_region=LabelEncoder()
le_heatwave=LabelEncoder()

df['City']=le_city.fit_transform(df['City'])
df['Region']=le_region.fit_transform(df['Region'])
df['Heatwave']=le_heatwave.fit_transform(df['Heatwave'])


X = df.drop('Heatwave',axis=1)
y =df['Heatwave']


X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train,y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]


print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))


ConfusionMatrixDisplay.from_predictions(y_test,y_pred)
plt.title('Confusion Matrix')
plt.show()

RocCurveDisplay.from_estimator(model,X_test,y_test)
plt.title("Roc Curve")
plt.show()




sample = pd.DataFrame({
    'City':[le_city.transform(['Delhi'])[0]],
    'MaxTemp':[46],
    'MinTemp':[33],
    'Humidity':[35],
    'WindSpeed':[5],
    "Region":[le_region.transform(['North'])[0]]
})

prediction = model.predict(sample)

if prediction[0]==1:
    print('HeatWave Likely')
else:
    print("No heatwave")

