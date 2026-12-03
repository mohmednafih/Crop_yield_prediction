import streamlit as st
import joblib

model = joblib.load("crop_yield_model.pkl")

print("Model type:", type(model))

print("Training columns:")
print(model.feature_names_in_)