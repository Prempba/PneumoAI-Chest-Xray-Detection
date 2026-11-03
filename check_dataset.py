import os

dataset_path = r"D:\Pneumonia_ResNet\dataset\archive\chest_xray"

folders = ["train", "test", "val"]
classes = ["NORMAL", "PNEUMONIA"]

for folder in folders:
    print("\n" + folder.upper())

    for class_name in classes:
        path = os.path.join(dataset_path, folder, class_name)

        if os.path.exists(path):
            images = os.listdir(path)
            print(class_name, ":", len(images))
        else:
            print(class_name, ": Folder not found")