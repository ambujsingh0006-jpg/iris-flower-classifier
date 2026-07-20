import streamlit as st
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

# Model train
iris = load_iris()
model = DecisionTreeClassifier(random_state=42)
model.fit(iris.data, iris.target)

# Web page
st.set_page_config(page_title="Iris Flower Classifier", page_icon="🌸")
st.title("🌸 Iris Flower Classifier")
st.write("Flower ki measurements enter karke uski category predict karo.")

sepal_length = st.number_input("Sepal length (cm)", min_value=0.0, value=5.1)
sepal_width = st.number_input("Sepal width (cm)", min_value=0.0, value=3.5)
petal_length = st.number_input("Petal length (cm)", min_value=0.0, value=1.4)
petal_width = st.number_input("Petal width (cm)", min_value=0.0, value=0.2)

if st.button("Predict Flower"):
    flower = [[sepal_length, sepal_width, petal_length, petal_width]]
    prediction = model.predict(flower)[0]
    flower_name = iris.target_names[prediction]

    st.success(f"Predicted flower: {flower_name.capitalize()}")
    