import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

data = pd.read_csv("dataset.csv")

# sample structure
X = data[['feature1']]
y = data['price']

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

# model = LinearRegression()
# model.fit(X_train, y_train)
model = DecisionTreeRegressor()
model.fit(X_train, y_train)

print("Model trained successfully")

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
