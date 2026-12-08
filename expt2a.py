import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


np.random.seed(0)
x = np.random.rand(100,1)

y = 2+3*x + np.random.rand(100,1)


regression_model = LinearRegression()
regression_model.fit(x,y)
y_pred = regression_model.predict(x)

rmse = np.sqrt(mean_squared_error(y,y_pred))
r2 = r2_score(y,y_pred)

print('Slope: ',regression_model.coef_)
print('Intercept: ',regression_model.intercept_)

print('Root mean squared error:',rmse)
print("R2 score :",r2)

plt.scatter(x,y,s=10)
plt.xlabel('x values')
plt.ylabel('y values')
plt.plot(x,y_pred,color='red')
plt.show()