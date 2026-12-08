import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('parkinsons.csv')
df= df.drop('name',axis=1)
X = df.drop('status',axis=1)
y=df['status']


scalar = StandardScaler()

X_scaled  = scalar.fit_transform(X)

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

print('Explained variance by PCA 1:',round(pca.explained_variance_ratio_[0],2))
print('Explained variance by PCA 2:',round(pca.explained_variance_ratio_[1],2))
print('Total variance:',round(pca.explained_variance_ratio_.sum(),2))

pca_df = pd.DataFrame(
    X_pca,
    columns=['PCA1','PCA2']
)

pca_df['status']=y.values

for status in y.unique():
    plt.scatter(
        pca_df[y==status]['PCA1'],
        pca_df[y==status]['PCA2'],
        label = status
    )

plt.show()