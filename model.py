import pandas as pd
from sklearn.linear_model import LinearRegression

data = pd.read_csv("data.csv")

X = data[['area', 'bedrooms', 'bathrooms', 'location']]
y = data['price']

model = LinearRegression()
model.fit(X, y)

def predict_price(area, bedrooms, bathrooms, location):
    return float(model.predict([[area, bedrooms, bathrooms, location]])[0])