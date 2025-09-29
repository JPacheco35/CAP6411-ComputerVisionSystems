import torch
import os
import glob
from os import listdir
from PIL import Image

# parse dataset folder for paths, labels
def get_data(images_path, classes_names):

    classes_name_ids = {} # name:number dict of classes (Running:0,Clapping:1,etc)
    images_paths = [] # list of all image paths
    image_labels = [] # list of all image labels

    for class_id, class_name in enumerate(classes_names):

        # get the path of each of the 15 classes (folders)
        class_path = os.path.join(images_path, class_name, "*.jpg")
        class_images_paths = glob.glob(class_path)

        # loop through each class
        for ip in class_images_paths:

            # add image path with is respective label
            images_paths.append(ip)
            image_labels.append(class_name)

        # new class, add a new name:number pairing
        if class_id not in classes_name_ids:
            classes_name_ids[class_name] = class_id

    return images_paths, image_labels, classes_name_ids


# actual custom dataset class
class human_action_recognition_dataset(torch.utils.data.Dataset):

    # on class instance creation
    def __init__(self, train_path, test_path, subset="train", transform=None):

        # the classes are just the names of each of the folder inside of train/test
        label_classes = list(set(listdir(train_path)))

        if subset == "train":
            images_path = train_path

        elif subset == "test":
            images_path = test_path

        # not train or test split, return error
        else:
            return -1

        # format dataset data and store it
        images_paths, image_labels, classes_name_ids = get_data(images_path=images_path,classes_names=label_classes)
        self.transform = transform
        self.labels = image_labels
        self.images = images_paths
        self.classes_name_ids = classes_name_ids


    # returns number of images in the dataset
    def __len__(self):
        return len(self.images)


    # returns an image with its label -> (AKA the name of the folder directly above it)
    def __getitem__(self, index):
        image, label = None, None

        if os.path.exists(self.images[index]):

            # get image
            image = Image.open(self.images[index])

            # apply random transforms here to prevent data overfitting
            if self.transform:
                image = self.transform(image)

            # get name of parent directory (AKA the label)
            label = self.classes_name_ids[self.labels[index]]

        return image, label