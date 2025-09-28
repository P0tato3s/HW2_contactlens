#-------------------------------------------------------------------------
# AUTHOR: John Li
# FILENAME: decision_tree_2.py
# SPECIFICATION: Train depth-limited decision trees on 3 training sets and
#                report the average accuracy on contact_lens_test.csv
# FOR: CS 4210- Assignment #2
# TIME SPENT: how long it took you to complete the assignment
#-----------------------------------------------------------*/

#IMPORTANT NOTE: YOU ARE ALLOWED TO USE ANY PYTHON LIBRARY TO COMPLETE THIS PROGRAM

#Importing some Python libraries
from sklearn import tree
import pandas as pd

dataSets = ['contact_lens_training_1.csv', 'contact_lens_training_2.csv', 'contact_lens_training_3.csv']

TEST_FILE = "contact_lens_test.csv"

# Exact column names in the CSVs
FEATURES = ['Age', 'Spectacle Prescription', 'Astigmatism', 'Tear Production Rate']
LABEL    = 'Recommended Lenses'

# Categorical mappings (train/test must use the same encodings)
age_map       = {'Young': 1, 'Prepresbyopic': 2, 'Presbyopic': 3}
spectacle_map = {'Myope': 1, 'Hypermetrope': 2}
astig_map     = {'No': 1, 'Yes': 2}
tear_map      = {'Reduced': 1, 'Normal': 2}
class_map     = {'Yes': 1, 'No': 2}

#Reading the test data in a csv file using pandas
dbTest = []
df_test = pd.read_csv('contact_lens_test.csv')
for _, row in df_test.iterrows():
    dbTest.append(row.tolist())

# Encode test features and labels
X_test = pd.DataFrame({
    'Age':                     df_test['Age'].map(age_map),
    'Spectacle Prescription':  df_test['Spectacle Prescription'].map(spectacle_map),
    'Astigmatism':             df_test['Astigmatism'].map(astig_map),
    'Tear Production Rate':    df_test['Tear Production Rate'].map(tear_map),
}, dtype='int64').to_numpy()

y_test = df_test[LABEL].map(class_map).astype('int64').to_numpy()

for ds in dataSets:

    dbTraining = []
    X = []
    Y = []

    #Reading the training data in a csv file using pandas
    # --> add your Python code here
    df_train = pd.read_csv(ds)
    for _, row in df_train.iterrows():
        dbTraining.append(row.tolist())

    # Encode training features and labels
    X = pd.DataFrame({
        'Age':                     df_train['Age'].map(age_map),
        'Spectacle Prescription':  df_train['Spectacle Prescription'].map(spectacle_map),
        'Astigmatism':             df_train['Astigmatism'].map(astig_map),
        'Tear Production Rate':    df_train['Tear Production Rate'].map(tear_map),
    }, dtype='int64').to_numpy()

    Y = df_train[LABEL].map(class_map).astype('int64').to_numpy()

    #Loop your training and test tasks 10 times here
    acc_list = []
    for i in range (10):

       # fitting the decision tree to the data using entropy as your impurity measure and maximum depth = 5
        clf = tree.DecisionTreeClassifier(criterion='entropy', max_depth=5, random_state=i)
        clf = clf.fit(X, Y)

       # Compare predictions with ground truth of the test set to compute accuracy
        yp = clf.predict(X_test)
        correct = (yp == y_test).sum()
        acc = correct / len(y_test)
        acc_list.append(acc)

    #Find the average of this model during the 10 runs (training and test set)
    final_acc = sum(acc_list) / len(acc_list)
    

    #Print the average accuracy of this model during the 10 runs (training and test set).
    #Your output should be something like that: final accuracy when training on contact_lens_training_1.csv: 0.2
    print(f'final accuracy when training on {ds}: {final_acc:.3f}')




