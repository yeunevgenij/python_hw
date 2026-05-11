import os
import pickle

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


def prepare_data():
    realty = pd.read_csv('HW9/data/realty_data.csv')

    realty = realty.dropna(subset=["price", "total_square", "floor"])

    realty = realty.drop(columns=['product_name', 'period', 'rooms', 'postcode', 'address_name',
                                  'lat', 'lon', 'object_type', 'city', 'settlement', 'district', 'area', 'description', 'source'])

    realty['price'] = realty['price'].astype(int)
    realty['total_square'] = realty['total_square'].astype(float)
    realty['floor'] = realty['floor'].astype(int)

    return realty


def train_model(realty):
    X, y = realty.drop('price', axis=1), realty['price']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=6000)

    model = LinearRegression()
    model.fit(X_train, y_train)

    with open('model_fitted.pkl', 'wb') as file:
        pickle.dump(model, file)


def read_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError("Model file not exists")

    with open(model_path, 'rb') as file:
        model = pickle.load(file)

    return model

