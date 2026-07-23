import os, cv2, numpy as np, pandas as pd, tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Input, GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, '..', 'dataset')
MODEL_DIR = os.path.join(BASE_DIR, '..', 'app', 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

IMG_SIZE = (128,128)
EPOCHS = 30
BATCH = 32

# Image folders
DIR1 = os.path.join(DATASET_DIR, 'HAM10000_images_part1')
DIR2 = os.path.join(DATASET_DIR, 'HAM10000_images_part2')
META = os.path.join(DATASET_DIR, 'HAM10000_metadata.csv')

def get_path(img_id):
    p1 = os.path.join(DIR1, img_id+'.jpg')
    p2 = os.path.join(DIR2, img_id+'.jpg')
    return p1 if os.path.exists(p1) else p2

# Load data
df = pd.read_csv(META)
df['path'] = df['image_id'].apply(get_path)
df = df[df['path'].apply(os.path.exists)]

X, y = [], []
for _, r in df.iterrows():
    img = cv2.imread(r['path'])
    if img is None: continue
    img = cv2.resize(img, IMG_SIZE)/255.0
    X.append(img)
    y.append(r['dx'])

X, y = np.array(X), np.array(y)
# Encode labels
le = LabelEncoder()
y_enc = le.fit_transform(y)
y_cat = to_categorical(y_enc)
# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.2, stratify=y_enc, random_state=42)
# Class weights
cw = compute_class_weight('balanced', classes=np.unique(y_enc), y=y_enc)
cw = dict(enumerate(cw))
# Model (MobileNetV2)
base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(128,128,3))
base.trainable = False

inp = Input(shape=(128,128,3))
x = base(inp, training=False)
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
out = Dense(len(le.classes_), activation='softmax')(x)

model = Model(inp, out)
model.compile(optimizer=Adam(1e-3),
              loss='categorical_crossentropy',
              metrics=['accuracy'])
# Train
model.fit(X_train, y_train,
          validation_split=0.2,
          epochs=EPOCHS,
          batch_size=BATCH,
          class_weight=cw)
# Save
model.save(os.path.join(MODEL_DIR, 'skin_disease_model.h5'))
np.save(os.path.join(MODEL_DIR, 'class_names.npy'), le.classes_)
print("✅ Training complete & model saved!")