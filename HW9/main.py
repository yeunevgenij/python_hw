import os

import pandas as pd
import streamlit as st
import numpy as np
from src.utils import prepare_data, train_model, read_model

st.set_page_config(
    page_title="Realty App",
)

model_path = 'model_fitted.pkl'

total_square = st.sidebar.number_input("How many squares do you want in your apartment?", 11.6, 1048.0, 35.6)


floor = st.sidebar.number_input("On which floor do you want to live?", 1, 53, 1)

# create input DataFrame

inputDF = pd.DataFrame(
         {
          "total_square": total_square,
          "floor": floor
        },
        index=[0],
  )

if not os.path.exists(model_path):
        train_data = prepare_data()
        train_data.to_csv('data.csv')
        train_model(train_data)

model = read_model('model_fitted.pkl')


preds = model.predict(inputDF).astype(int)
preds = np.clip(preds, 3_200_000, 900_000_000)

st.image("HW9/imgs/house.jpg", width=900)
if st.sidebar.button("Do an estimation"):
    st.write(f"Your price based on the information provided is: {preds} rubles")
