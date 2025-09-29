import argparse
import os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import os
import time
from dataset import human_action_recognition_dataset
from model import DinoV2_HAR, DinoV2_HAR_NOFA

os.environ['XFORMERS_DISABLED'] = '1'

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# transform data for validation use
val_transform = transforms.Compose([

    # resize to 224x224 which is what resnet-18 uses
    transforms.Resize((224, 224)),

    # convert images to tensors and normalize
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# load test dataset
test_dataset = human_action_recognition_dataset(train_path='data/train', test_path='data/test', subset='test',transform=val_transform)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=4)



# transform data for training use
transform = transforms.Compose([

    # resize to 224x224 which is what resnet-18 uses
    transforms.Resize((224, 224)),

    # convert images to tensors and normalize
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# loads all images in the given directory, makes prediction on each one
def predict_images(model):
    # model evaluation portion
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        # process each batch of validation data
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            # calc loss and accuracy for batch
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    # calc loss and accuracy for validation dataset
    val_acc = 100 * correct / total

    return val_acc, correct, total

if __name__ == "__main__":

    ''' Run Test Eval on NOFA Model'''
    start_time = time.time()

    # load model
    model_NOFA = DinoV2_HAR_NOFA(classifier_weights_path="dinoV2_finetuned_NOFA_har.pth")  # No Flash Attention
    checkpoint = torch.load('dinoV2_finetuned_NOFA_har.pth', weights_only=True, map_location=device)

    # reverse class_name_ids so that we can search for class name by index instead
    class_labels = checkpoint['class_name_ids']
    test_dataset.classes_name_ids = class_labels

    # Set the model to evaluation mode
    model_NOFA.eval()

    # Get all of the predicted labels
    test_accuracy, correct, total  = predict_images(model_NOFA)

    # Print the result
    print(f"Model Accuracy [{correct}/{total}]: {test_accuracy}")

    print("Total Runtime = " + str(time.time()-start_time))



    ''' Run Test Eval on FA Model'''
    start_time = time.time()

    # load model
    model_FA = DinoV2_HAR(classifier_weights_path="dinoV2_finetuned_FA_har.pth")  # No Flash Attention
    checkpoint = torch.load('dinoV2_finetuned_FA_har.pth', weights_only=True, map_location=device)

    # reverse class_name_ids so that we can search for class name by index instead
    class_labels = checkpoint['class_name_ids']
    test_dataset.classes_name_ids = class_labels

    # Set the model to evaluation mode
    model_NOFA.eval()

    # Get all of the predicted labels
    test_accuracy, correct, total  = predict_images(model_FA)

    # Print the result
    print(f"Model Accuracy [{correct}/{total}]: {test_accuracy}")

    print("Total Runtime = " + str(time.time()-start_time))