import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle


data = {
    'sqft': [700, 900, 1200, 1500, 1800, 2200, 2500, 3000],
    'bhk': [1, 2, 2, 3, 3, 4, 4, 5],
    'bath': [1, 2, 2, 2, 3, 3, 4, 4],
    'price': [30, 45, 60, 75, 90, 110, 130, 160] 
}


df = pd.DataFrame(data)

print("--- output are there---")
print(df)

X = df[['sqft', 'bhk', 'bath']]
y = df['price']


model = LinearRegression()


model.fit(X, y)
print("\n")


sample_house = [[1000, 2, 2]]
predicted_price = model.predict(sample_house)
print(f"🏠 १००० SqFt, २ BHK घराची अंदाजित किंमत: ₹ {round(predicted_price[0], 2)} लाख")


with open('model.pkl', 'wb') as file:
    pickle.dump(model, file)

print( 'model.pkl')