import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import pickle
import os


df = pd.read_csv('vehicles.csv')  


df_encoded = pd.get_dummies(df, columns=['vehicle', 'fuel', 'seller', 'transmission'], drop_first=True)


X = df_encoded.drop('selling_price', axis=1)  
y = df_encoded['selling_price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = RandomForestRegressor()
model.fit(X_train, y_train)


os.makedirs('artifacts', exist_ok=True) 
with open('artifacts/model.pkl', 'wb') as f:
    pickle.dump(model, f)

print(" Model retrained and saved successfully!")
