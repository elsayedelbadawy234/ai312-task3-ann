# AI312 Task 3: handwritten digit recognition with a multilayer perceptron

An interactive Streamlit demo for the AI312 Computational Intelligence mini project, Task 3 (ANN in AI applications): it trains a scikit-learn `MLPClassifier` on the 8x8 handwritten digits dataset that ships with scikit-learn (1,797 digits, 1,437 for training and 360 held out, stratified), lets you switch between a 16-unit and a 128-unit ReLU hidden layer, and reports measured test accuracy, test errors, train accuracy and test log loss. Three tabs cover picking a held-out test digit, drawing a digit on an 8x8 grid, and the measured performance (confusion matrix plus per-class precision and recall). Everything is computed when the app starts; nothing is hard-coded.

Run it with `pip install -r requirements.txt` and then `streamlit run app.py`.
