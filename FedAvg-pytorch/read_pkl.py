import os
import glob
import pickle

# 自动搜索当前项目下所有 pkl 文件
pkl_files = glob.glob("./**/*.pkl", recursive=True)

if len(pkl_files) == 0:
    print("没有找到任何 .pkl 文件")
    exit()


# print("找到以下 pkl 文件：")
# for i, p in enumerate(pkl_files):
#     print(f"[{i}] {p}")

# 默认读取最新修改的 pkl 文件
file_name = f"/root/autodl-tmp/test2/fedavg/Federated-Learning-PyTorch-master/save/objects/cifar_cnn_continual_100_T[2-2-2-2-2]_C[1.0]_iid[1]_E[5]_B[32].pkl"
file_name = f"/root/autodl-tmp/test2/fedavg/Federated-Learning-PyTorch-master/save/objects/cifar_cnn_continual_100_T[3-3-4]_C[1.0]_iid[1]_E[5]_B[32].pkl"
file_name = f"/root/autodl-tmp/test2/fedavg/Federated-Learning-PyTorch-master/save/objects/fmnist_cnn_continual_100_T[2-2-2-2-2]_C[1.0]_iid[1]_E[5]_B[32].pkl"
file_name = f"/root/autodl-tmp/test2/fedavg/Federated-Learning-PyTorch-master/save/objects/fmnist_cnn_continual_100_T[3-3-4]_C[1.0]_iid[1]_E[5]_B[32].pkl"

with open(file_name, "rb") as f:
    obj = pickle.load(f)

# print("\n==============================")
# print("pkl 对象类型：", type(obj))
# print("==============================")

# def print_final_value(name, value):
#     print(f"\n{name}:")
#     print("类型:", type(value))

#     if isinstance(value, (list, tuple)):
#         print("长度:", len(value))
#         if len(value) > 0:
#             print("最后一个值:", value[-1])
#             if len(value) >= 5:
#                 print("最后5个值:", value[-5:])
#             else:
#                 print("全部值:", value)

#     elif hasattr(value, "shape"):
#         print("shape:", value.shape)
#         try:
#             print("最后一个值:", value[-1])
#         except Exception:
#             print("内容:", value)

#     else:
#         print("值:", value)


# # 如果是字典
# if isinstance(obj, dict):
#     print("这是一个 dict，包含 keys：")
#     print(obj.keys())

#     for k, v in obj.items():
#         print_final_value(k, v)

# # 如果是 list 或 tuple
# elif isinstance(obj, (list, tuple)):
#     print(f"这是一个 {type(obj)}，长度为：{len(obj)}")

#     for i, item in enumerate(obj):
#         print_final_value(f"obj[{i}]", item)

# # 其他类型
# else:
#     print("内容：")
#     print(obj)
# with open(file_name, "rb") as f:
#     obj = pickle.load(f)
train_loss = obj[0]
train_acc = obj[1]
test_acc = obj[2]
metric = obj[3]
task_classes = obj[4]
print("文件:", file_name)
print("任务划分:", task_classes)
print("任务数:", len(task_classes))
print("每个任务训练轮数:", [len(x) for x in train_loss])
print("\n每个任务测试准确率:")
for i, acc in enumerate(test_acc):
    print(f"Task {i+1}: {acc*100:.2f}%")
print("\n最终平均测试准确率: {:.2f}%".format(sum(test_acc) / len(test_acc) * 100))
print("obj[3]:", metric)
print("obj[3] 最后一个值:", metric[-1])