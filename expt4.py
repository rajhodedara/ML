import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score

df=pd.read_csv('agriculture_irrigation_100 (3) (1).csv')

print(df.head(10))

X = df.drop('Irrigation',axis=1)
y=df['Irrigation']


X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)

print('MAE: ',mean_absolute_error(y_test,y_pred))
print('MSE: ',mean_squared_error(y_test,y_pred))
print('R2: ',r2_score(y_test,y_pred))

plt.scatter(y_test,y_pred,label='Predicted values')

min_val = min(y_test.min(),y_pred.min())
max_val = max(y_test.max(),y_pred.max())

plt.plot([min_val,max_val],
         [min_val,max_val],
         color = 'r',
         linewidth=2,
         label = 'Ideal Prediction Line')

plt.xlabel('Actual Irrigation')
plt.ylabel('Predicted Irrigation')
plt.legend()
plt.grid(True)
plt.show()


X_gd = df.drop('Irrigation',axis=1).values
print(X_gd)

y_gd = df['Irrigation'].values
print(y_gd)

X_gd_mean = np.mean(X_gd,axis=0)
X_gd_std = np.std(X_gd,axis=0)


X_gd=(X_gd-X_gd_mean)/X_gd_std
print(X_gd)
iterations =1000
rate = 0.01

b=0
m=np.zeros(X_gd.shape[1])
n = len(X_gd)
print(n)

cost_history=[]
for i in range(iterations):
    y_pred = X_gd @ m + b
    cost = 1/n*np.sum((y_pred-y_gd)**2)

    dm = 2/n *(X_gd.T @ (y_pred-y_gd))
    db = 2/n * np.sum((y_pred-y_gd))

    m=m-rate*dm
    b=b-rate*db

    cost_history.append(cost)

    if i%100==0:
        print('Iteration:',i,'Cost',cost)


print('m:',m)
print('b:',b)
print('Cost:',cost)

plt.plot(range(iterations),cost_history)
plt.xlabel('Iterations')
plt.ylabel('Cost')
plt.title('Cost vs Iteration')
plt.show()


plt.scatter(y_gd,y_pred)

min_val = min(y_gd.min(),y_pred.min())
max_val = max(y_gd.max(),y_pred.max())

plt.plot([min_val,max_val],
         [min_val,max_val],
        color='r',
        label = 'Ideal pred',
        linewidth=2,)

plt.xlabel('Actual Irrigation')
plt.ylabel('Predicted irrigation')
plt.legend()
plt.grid(True)
plt.show()