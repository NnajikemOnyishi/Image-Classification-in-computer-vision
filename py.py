# %% [markdown]
# # Image Classification with Scikit-Learn
# 
# 1. **Load & Resize:** Read images (`cv2.imread` / `skimage`) and resize all of them to a uniform dimension (e.g., `64×64`).
# 2. **Flatten & Label:** Convert each image into a 1D feature vector (`.flatten()`), stack into `X`, and store corresponding class labels in `y`.
# 3. **Split & Scale:** Split data with `train_test_split` and normalize pixel values (e.g., `/ 255.0` or `StandardScaler`).
# 4. **Train:** Fit a classifier (e.g., `SVC`, `RandomForestClassifier`, or `LogisticRegression`) on `X_train, y_train` (tune with `GridSearchCV` if needed).
# 5. **Evaluate:** Run `.predict(X_test)` and check performance using `accuracy_score` or `classification_report`.

# %%
import os
from skimage.io import imread
from skimage.transform import resize
from sklearn.model_selection import train_test_split
import numpy as np

# %%
input_dir = "C:/Users/Administrator/Documents/Image Classifier/images"
categories = ["empty","not_empty"]
data = []
labels = []
for category_idx, category in enumerate(categories):
    for file in os.listdir(os.path.join(input_dir, category)):
        file_path = os.path.join(input_dir,category,file)
        img = imread(file_path)
        imgr = resize(img, (15,15))
        data.append(imgr.flatten())
        labels.append(category_idx)

# %%
data = np.asarray(data)
labels = np.asarray(labels)

# %%
data_tr,data_te,label_tr,label_te = train_test_split(data,labels, test_size=0.3, stratify=labels, random_state=42)

# %%
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

classifier = SVC()
parameters = [{'gamma': [0.01, 0.001, 0.0001], 'C': [1, 10, 100, 1000]}]
gridsearch = GridSearchCV(classifier, parameters)
gridsearch.fit(data_tr,label_tr)


# %%
best_model = gridsearch.best_estimator_

# %%
input = ###


# %%
predict = best_model.predict()


