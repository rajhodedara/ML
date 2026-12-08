import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.linear_model import LinearRegression

df = pd.read_csv('Sugarcane_Irrigation_Linear_Regression_Dataset_1000.csv')

print(df.head(10))


le = LabelEncoder()
df['Growth_Stage']=le.fit_transform(df['Growth_Stage'])


X = df.drop('Daily_Irrigation_Requirement(L/day)',axis=1)
y= df['Daily_Irrigation_Requirement(L/day)']


X_train,X_test ,y_train,y_test= train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

regression_model = LinearRegression()

regression_model.fit(X_train,y_train)

y_pred = regression_model.predict(X_test)

mae = mean_absolute_error(y_test,y_pred)
mse = mean_squared_error(y_test,y_pred)
rmse=np.sqrt(mse)
r2 = r2_score(y_test,y_pred)

plt.scatter(y_test,y_pred,color = "blue",label='Predicted values')

min_val = min(y_test.min(),y_pred.min())
max_val = max(y_test.max(),y_pred.max())

plt.plot([min_val,max_val],
         [min_val,max_val],
         color='r',
         linewidth = 2,
         label = "Ideal Prediction")

plt.xlabel('Actual Irrigation req')
plt.ylabel("Predicted Irrigation req")
plt.title("Actual vs Predicted Irrigation req")
plt.legend()
plt.grid(True)
plt.show()
