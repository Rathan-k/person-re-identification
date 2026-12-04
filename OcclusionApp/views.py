import matplotlib
matplotlib.use('Agg')
from django.shortcuts import render
from django.template import RequestContext
from django.contrib import messages
from django.http import HttpResponse
import os
import pickle
import os
from django.core.files.storage import FileSystemStorage
import io
import base64
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
import cv2
from sklearn.model_selection import train_test_split
import seaborn as sns
from sklearn.metrics import confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import os
from keras.callbacks import ModelCheckpoint
from sklearn.metrics import accuracy_score
import os, pickle
from keras.utils import to_categorical

global uname, graph, model
global accuracy, precision, recall, fscore, conf_matrix

accuracy = []
precision = []
recall = [] 
fscore = []

#creating patches layer to divide image based on number of patches and embedding dimenskion
class Patches(layers.Layer):
    def __init__(self, patch_size, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size

    def call(self, images):
        batch_size = tf.shape(images)[0]
        patches = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding="VALID",
        )
        patch_dims = patches.shape[-1]
        patches = tf.reshape(patches, [batch_size, -1, patch_dims])
        return patches
      
#initialize patch encoder using number of patches and projection dimension of image  
class PatchEncoder(layers.Layer):
    def __init__(self, num_patches, projection_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_patches = num_patches
        self.projection_dim = projection_dim
        self.projection = layers.Dense(units=projection_dim)
        self.position_embedding = layers.Embedding(
            input_dim=num_patches, output_dim=projection_dim
        )

    def call(self, patches):
        positions = tf.range(start=0, limit=self.num_patches, delta=1)
        encoded = self.projection(patches) + self.position_embedding(positions)
        return encoded

#function to create OAVIT model by employing patch size, num patches and transformer layer
def getOAVIT():
    image_size=64 #defining OAVIT model parameters
    patch_size = 8
    num_patches = (image_size // patch_size) ** 2
    projection_dim=64
    num_heads=8
    transformer_units=[128, 64]
    mlp_head_units=[128, 64]
    transformer_layers=8
    num_classes=20
    inputs = layers.Input(shape=(image_size, image_size, 3))
    patches = Patches(patch_size)(inputs)
    encoded_patches = PatchEncoder(num_patches, projection_dim)(patches)
    #creating 8 different transformer layers with different number of training neurons and attention layer
    for _ in range(transformer_layers):
        x1 = layers.LayerNormalization(epsilon=1e-6)(encoded_patches)
        #creating attention layer to handle occlusion on each patch
        attention_output = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=projection_dim, dropout=0.1
        )(x1, x1)
        x2 = layers.Add()([attention_output, encoded_patches])
        x3 = layers.LayerNormalization(epsilon=1e-6)(x2)
        x3 = layers.Dense(units=transformer_units[0], activation="relu")(x3)
        x3 = layers.Dropout(0.1)(x3)
        x3 = layers.Dense(units=transformer_units[1])(x3)
        encoded_patches = layers.Add()([x3, x2])

    representation = layers.LayerNormalization(epsilon=1e-6)(encoded_patches)
    representation = layers.GlobalAveragePooling1D()(representation)
    features = layers.Dropout(0.5)(representation)

    for units in mlp_head_units:
        features = layers.Dense(units, activation="relu")(features)
        features = layers.Dropout(0.5)(features)

    outputs = layers.Dense(num_classes, activation="softmax")(features)
    model = keras.Model(inputs=inputs, outputs=outputs)
    return model

#function to calculate all metrics
def calculateMetrics(algorithm, y_test, predict):
    global graph
    a = accuracy_score(y_test,predict)*100
    p = precision_score(y_test, predict,average='macro') * 100
    r = recall_score(y_test, predict,average='macro') * 100
    f = f1_score(y_test, predict,average='macro') * 100
    a = round(a, 3)
    p = round(p, 3)
    r = round(r, 3)
    f = round(f, 3)
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)      

X_train = np.load('model/X_train.npy')
y_train = np.load('model/y_train.npy')
occ_X_test = np.load('model/occ_X_test.npy')
occ_y_test = np.load('model/occ_y_test.npy')
train = []
test = []
for i in range(len(X_train)):
  img = X_train[i]
  img = img.transpose((1, 2, 0))
  img = cv2.resize(img, (64, 64))
  train.append(img)
X_train = np.asarray(train)
indices = np.arange(X_train.shape[0])
np.random.shuffle(indices)
X_train = X_train[indices]
y_train = y_train[indices]

X_train, X_test, y_train, y_test = train_test_split(X_train, y_train, test_size=0.2) #split dataset into train and test

X_train = X_train.astype('float32')
X_train = X_train/255
X_test = X_test.astype('float32')
X_test = X_test/255
indices = np.arange(X_train.shape[0])
np.random.shuffle(indices)
X_train = X_train[indices]
y_train = y_train[indices]
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)
model = getOAVIT()
model.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy"])
if os.path.exists("model/oavit_weights.keras") == False:
  model_check_point = ModelCheckpoint(filepath='model/oavit_weights.keras', verbose = 1, save_best_only = True)
  hist = model.fit(X_train, y_train, batch_size=32, epochs = 60, validation_data=(X_test, y_test), callbacks=[model_check_point], verbose=1)
  f = open('model/oavit_history.pckl', 'wb')
  pickle.dump(hist.history, f)
  f.close()
else:
  model.load_weights("model/oavit_weights.keras")
predict = model.predict(X_test)
predict = np.argmax(predict, axis=1)
y_test1 = np.argmax(y_test, axis=1)
calculateMetrics("OAVIT Full Body Images", y_test1, predict)
conf_matrix = confusion_matrix(y_test1, predict)

occ_X_test = occ_X_test.astype('float32')
occ_X_test = occ_X_test/255
predict = model.predict(occ_X_test)
predict = np.argmax(predict, axis=1)
calculateMetrics("OAVIT Occluded Body Images", occ_y_test, predict)

def TrainModels(request):
    if request.method == 'GET':
        global accuracy, precision, recall, fscore, conf_matrix
        labels = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8', 'P9', 'P10', 'P11', 'P12', 'P13', 'P14', 'P15', 'P16', 'P17', 'P18', 'P19', 'P20']
        output='<table border=1 align=center width=100%><tr><th><font size="" color="black">Algorithm Name</th><th><font size="" color="black">Data Type</th><th><font size="3" color="black">Accuracy</th>'
        output += '<th><font size="3" color="black">Precision</th><th><font size="3" color="black">Recall</th><th><font size="3" color="black">FSCORE</th>'
        output+='</tr>'
        algorithms = ['OAVIT', 'OAVIT']
        data_types = ['Full Body', 'Occluded Body']
        for i in range(len(algorithms)):
            output += '<tr><td><font size="3" color="black">'+algorithms[i]+'</td><td><font size="" color="black">'+data_types[i]+'</td><td><font size="3" color="black">'+str(accuracy[i])+'</td><td><font size="3" color="black">'+str(precision[i])+'</td>'
            output += '<td><font size="3" color="black">'+str(recall[i])+'</td><td><font size="3" color="black">'+str(fscore[i])+'</td></tr>'
        output+= "</table></br>"
        df = pd.DataFrame([['OAVIT Full Body','Accuracy',accuracy[0]],['OAVIT Full Body','Precision',precision[0]],['OAVIT Full Body','Recall',recall[0]],['OAVIT Full Body','FSCORE',fscore[0]],
                           ['OAVIT Occluded Body','Accuracy',accuracy[1]],['OAVIT Occluded Body','Precision',precision[1]],['OAVIT Occluded Body','Recall',recall[1]],['OAVIT Occluded Body','FSCORE',fscore[1]],
                          ],columns=['Parameters','Algorithms','Value'])
        figure, axis = plt.subplots(nrows=1, ncols=2,figsize=(10, 3))#display original and predicted segmented image
        axis[0].set_title("Confusion Matrix Prediction Graph")
        axis[1].set_title("All Algorithms Performance Graph")
        ax = sns.heatmap(conf_matrix, xticklabels = labels, yticklabels = labels, annot = True, cmap="viridis" ,fmt ="g", ax=axis[0]);
        ax.set_ylim([0,len(labels)])    
        df.pivot(index="Parameters", columns="Algorithms", values="Value").plot(ax=axis[1], kind='bar')
        plt.title("All Algorithms Performance Graph")
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        #plt.close()
        img_b64 = base64.b64encode(buf.getvalue()).decode()
        plt.clf()
        plt.cla()
        context= {'data':output, 'img': img_b64}
        return render(request, 'UserScreen.html', context)

def PredictAction(request):
    if request.method == 'POST':
        labels = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8', 'P9', 'P10', 'P11', 'P12', 'P13', 'P14', 'P15', 'P16', 'P17', 'P18', 'P19', 'P20']
        filename = request.FILES['t1'].name
        image = request.FILES['t1'].read() #reading uploaded file from user
        if os.path.exists("OcclusionApp/static/"+filename):
            os.remove("OcclusionApp/static/"+filename)
        with open("OcclusionApp/static/"+filename, "wb") as file:
            file.write(image)
        file.close()
        img = cv2.imread("OcclusionApp/static/"+filename)
        img = cv2.resize(img, (64, 64))
        image = []
        image.append(img)
        img = np.asarray(image)
        img = img.astype('float32')
        img = img/255
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)
        model = getOAVIT()
        model.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy"])
        model.load_weights("model/oavit_weights.keras")
        predict = model.predict(img)
        predict = np.argmax(predict)
        print(predict)
        img = cv2.imread("OcclusionApp/static/"+filename)
        img = cv2.resize(img, (600,300))#display image with predicted output
        cv2.putText(img, "Person ReID ===> "+labels[predict], (10, 60),  cv2.FONT_HERSHEY_SIMPLEX,0.7, (255, 0, 0), 2)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        plt.imshow(img)
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        plt.close()
        img_b64 = base64.b64encode(buf.getvalue()).decode() 
        context= {'data':"<font size=3 color=blue>Person ReID ===> "+labels[predict]+"</font>", 'img': img_b64}
        return render(request, 'UserScreen.html', context)

def Predict(request):
    if request.method == 'GET':
        return render(request, 'Predict.html', {})    

def UserLogin(request):
    if request.method == 'GET':
       return render(request, 'UserLogin.html', {})    

def index(request):
    if request.method == 'GET':
        return render(request, 'index.html', {})   

def UserLoginAction(request):
    if request.method == 'POST':
        global uname
        username = request.POST.get('t1', False)
        password = request.POST.get('t2', False)
        if username == "admin" and password == "admin":
            context= {'data':'welcome '+username}
            return render(request, 'UserScreen.html', context)
        else:
            context= {'data':'login failed'}
            return render(request, 'UserLogin.html', context)        
    

def LoadDataset(request):
    if request.method == 'GET':
        global X, Y
        labels = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8', 'P9', 'P10', 'P11', 'P12', 'P13', 'P14', 'P15', 'P16', 'P17', 'P18', 'P19', 'P20']
        output = "Total Persons found in Dataset = <font size=3 color=blue>20</font><br/>"
        output = "Each Person having 5 images in dataset 20 persons * 5 images = <font size=3 color=blue>100</font><br/>"
        output += "Dataset images after augmentation = <font size=3 color=blue>"+str(X_train.shape[0] + X_test.shape[0])+"</font><br/>"
        output += "<br/>Person ID Labels found in Dataset = "+str(labels)+"<br/>"
        output += "<br/>Dataset Train & Test Split Details<br/>"
        output += "80% images using to train OAVIT : <font size=3 color=blue>"+str(X_train.shape[0])+"</font><br/>"
        output += "20% images using to test OAVIT : <font size=3 color=blue>"+str(X_test.shape[0])+"</font><br/><br/>"
        context= {'data':output}
        return render(request, 'UserScreen.html', context)      

