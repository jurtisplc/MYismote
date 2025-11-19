from imblearn.under_sampling import TomekLinks
from ISMOTE import ISMOTE
from matplotlib import pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, f1_score, precision_score, roc_auc_score, confusion_matrix
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
import pandas as pd
from xgboost import XGBClassifier
from sklearn import svm
import pre
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.over_sampling import KMeansSMOTE,BorderlineSMOTE,ADASYN,RandomOverSampler
# Tải bộ dữ liệu
X_train, X_test, y_train, y_test,length,imbalanceLabel,att= pre.dataset('train.CSV')# Tham số thứ năm là biến mất cân bằng
# Phân chia tập huấn luyện và tập kiểm tra

data = pd.read_csv('t_last.csv', encoding='gbk')

X_train = data.iloc[:, :-1].values
y_train = data.iloc[:, -1].values

smote=RandomOverSampler(random_state=10)
X_train, y_train=smote.fit_resample(X_train, y_train)


# oversample = ISMOTE(random_state=42, k_neighbors=2) # Thử với k=2 hoặc 3
# X_train, y_train = oversample.fit_resample(X_train, y_train)

model1 = XGBClassifier(max_depth=6)
model2 = KNeighborsClassifier()
model3 = DecisionTreeClassifier()
model4 = MLPClassifier()
model5 = GradientBoostingClassifier(n_estimators=100)
model6 = svm.SVC(probability=True)
# Định nghĩa mô hình Bagging tích hợp
bc = BaggingClassifier(estimator= model1, n_estimators=3, max_samples=1.0, max_features=1.0, random_state=42)
# Sử dụng mô hình tích hợp để huấn luyện
bc.estimators_ = [model2,model6,model4,model5,model3]
bc.fit(X_train, y_train)

pred = bc.predict(X_test)
# Xuất độ chính xác sau khi tích hợp
accuracy = accuracy_score(y_test, pred)
print("Độ chính xác sau khi tích hợp：", accuracy)

n_classes = 4
auc_scores = []
for i in range(n_classes):
    y_test_binary = (y_test == i)
    clf_pred_binary = (pred == i)
    auc_i = roc_auc_score(y_test_binary, clf_pred_binary)
    auc_scores.append(auc_i)
# Tinh toán Macro AUC
macro_auc = sum(auc_scores) / n_classes
print("AUC Scores for Each Class:", auc_scores)



from sklearn import metrics
acc=accuracy_score(y_test, pred)
recall=recall_score(y_test, pred,average='macro')
F1=f1_score(y_test, pred,average='macro')
pre = precision_score(y_test, pred, average='macro')
#print("auc: ",auc)
print("acc: ",acc)
print("pre: ",pre)
print("recall: ",recall)
print("F1: ",F1)
print("Macro AUC:", macro_auc)


probabilities = bc.predict_proba(X_test)
cm = confusion_matrix(y_test, pred)
target_names = ['hy', 'ga', 'Ip', 'Ct']
n_classes = 4
specificity_list = []
ppv_list = []
npv_list = []
# Lặp qua từng lớp, t đại diện cho từng lớp 0,1,2,3,...
for t in range(n_classes):
        # Đặt lớp thứ i làm mẫu dương, các lớp khác làm mẫu âm
    y_true_t = [1 if y == t else 0 for y in y_test]
    y_pred_t = [1 if y == t else 0 for y in pred]
        # Tạo nhãn nhị phân cho lớp t, nếu mẫu thuộc lớp t thì gán nhãn 1, ngược lại gán nhãn 0
    conf_matrix_i = confusion_matrix(y_true_t, y_pred_t)
    tn_i, fp_i, fn_i, tp_i = conf_matrix_i.ravel()
        # Tạo ma trận nhầm lẫn cho lớp t
    specificity_i = tn_i / (tn_i + fp_i)
    ppv_i = tp_i / (tp_i + fp_i) if (tp_i + fp_i) > 0 else 0
    npv_i = tn_i / (tn_i + fn_i)
        # Tính toán spec, PPV và NPV cho lớp t
    specificity_list.append(specificity_i)
    ppv_list.append(ppv_i)
    npv_list.append(npv_i)
        # Lưu các giá trị vào danh sách tương ứng
cm = confusion_matrix(y_test, pred)
        # Tạo ma trận nhầm lẫn nhãn thật và nhãn dự đoán



max_acc = 0
results = []

print(cm)
print(max_acc)
    # In ra ma trận nhầm lẫn và max_acc (hiện tại đang bằng 0)
iris_target_names = ['Ah', 'Aga', 'Ip', 'Ct']
fig, ax = plt.subplots()
    # tạo figure và axis để vẽ
im = ax.imshow(cm, cmap='Blues')
    # hiển thị cm như một ảnh với nền màu xanh dương
ax.set_xticks(np.arange(len(iris_target_names)))
ax.set_yticks(np.arange(len(iris_target_names)))
ax.set_xticklabels(iris_target_names, rotation=45, ha='right', va='center')
ax.set_yticklabels(iris_target_names, rotation=0, ha='right', va='center')
plt.setp(ax.get_xticklabels(), ha='right', rotation_mode='anchor')
for i in range(len(iris_target_names)):
    for j in range(len(iris_target_names)):
        text = ax.text(j, i, cm[i, j], ha='center', va='center', color='k')
    # Viết giá trị của mỗi ô trong ma trận nhầm lẫn
ax.set_title('Confusion Matrix') 
    # Tiêu đề của biểu đồ
plt.tight_layout() # Tránh tràn lề
plt.colorbar(im)   # Thanh màu biểu diễn cường độ
ax.set_xlim(-0.5, 4 - 0.5)
ax.set_ylim(4 - 0.5, -0.5)
    # Đảo chiều trục y để hiển thị đúng hướng (do imshow mặc định đảo ngược trục y)
plt.subplots_adjust(left=0.15, bottom=0.15, right=0.85, top=0.85, wspace=0.1, hspace=0.1)
    # Điều chỉnh lề biểu đồ
plt.show()

