import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report


df = pd.read_csv('EXPT-5-Satellite_Telemetry_KNN_50_Rows - EXPT-5-Satellite_Telemetry_KNN_50_Rows.csv')

df = df.drop('Telemetry_ID',axis=1)
X = df.drop('Satellite_Status',axis=1)
y=df['Satellite_Status']


X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
k=3
model = KNeighborsClassifier(n_neighbors=k)

model.fit(X_train_scaled,y_train)

y_pred = model.predict(X_test_scaled)


print('Accuracy: ',accuracy_score(y_test,y_pred))

print('=============Classification Report==========')


print(classification_report(y_test,y_pred))




# Step 8: Predict New Satellite Status

new_data = pd.DataFrame({
    "Temperature_C": [25.0],
    "Battery_Voltage_V": [12.5],
    "Battery_Current_A": [1.8],
    "Solar_Panel_Voltage_V": [18.5],
    "Signal_Strength_dBm": [-65.0],
    "Power_Consumption_W": [42.0],
    "Attitude_Error_deg": [2.0],
    "Telemetry_Latency_ms": [120.0]
})

new_data_scaled = scaler.transform(new_data)

prediction = model.predict(new_data_scaled)

print("Predicted Satellite Status:", prediction[0])




plt.figure(figsize=(8,5))

for status in y.unique():
    plt.scatter(
        df[y==status]['Temperature_C'],
        df[y==status]['Signal_Strength_dBm'],
        label = status
    )

plt.scatter(25.0,-65.0,color='r',s=200,marker='*',label = 'new satellite')

plt.xlabel('Temperature (C)')
plt.ylabel('Signal Strength (dBm)')
plt.title('Satellite Status Classification using Knn')
plt.legend()
plt.grid(True)
plt.show()



