import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report


df = pd.read_csv('climate_svm_binary_dataset.xlsx - climate_svm_binary_dataset.csv')

df = df.drop('Sample',axis=1)

X = df.drop('Climate_Class',axis=1)
y = df['Climate_Class']

X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    )

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.fit_transform(X_test)

model = SVC(kernel='linear')
model.fit(X_train,y_train)

y_pred = model.predict(X_test)


print("Accuracy:", accuracy_score(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred))


# select 2 features
X_2d =df[['Temperature_C','Humidity_Percent']]
y_2d = df['Climate_Class']

scaler_2d = StandardScaler()
X_scaled = scaler_2d.fit_transform(X_2d)

model_2d = SVC(kernel='linear')
model_2d.fit(X_scaled,y_2d)

for status in y_2d.unique():
    plt.scatter(
        X_scaled[y_2d==status,0],
        X_scaled[y_2d==status,1],
        label = status
    )

w = model_2d.coef_[0]
b = model_2d.intercept_[0]

x_line = np.linspace(
    X_scaled[:,0].min(),
    X_scaled[:,0].max(),
    100
)

y_line = -(w[0] * x_line+b)/w[1]

plt.plot(x_line,y_line,color='r',label='Decision Boundary')


plt.scatter(
    model_2d.support_vectors_[:,0],
    model_2d.support_vectors_[:,1],
    facecolor='none',
    edgecolor='black',
    s=100,
    label = 'Support vectors'

)

plt.xlabel("Temperature (Scaled)")
plt.ylabel("Humidity (Scaled)")
plt.title("SVM Decision Boundary")
plt.legend(loc='upper right')
plt.grid()
plt.show()
