import argparse
import torch
from torchvision import models, transforms
from PIL import Image
import json
import matplotlib.pyplot as plt
import os


# load trained model
model = models.resnet18(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, 15)
checkpoint=torch.load('resnet18_har.pth',weights_only=True)
model.load_state_dict(checkpoint['model_state_dict'])

# reverse class_name_ids so that we can search for class name by index instead
class_labels = checkpoint['class_name_ids']
class_labels = {index: label for label, index in class_labels.items()}

# Set the model to evaluation mode
model.eval()


# transform data for training use
transform = transforms.Compose([

    # resize to 224x224 which is what resnet-18 uses
    transforms.Resize((224, 224)),

    # convert images to tensors and normalize
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# loads all images in the given directory, makes prediction on each one
def predict_images(image_path):

    predicted_labels=[]

    # open directory
    directory = image_path

    for filename in os.listdir(directory):

        # only run model on .jpeg, .png, and .jpg (Images)
        if filename.lower().endswith(('.jpeg', '.png', '.jpg')):
            file_path = os.path.join(directory, filename)
            if os.path.isfile(file_path):

                img = Image.open(file_path)

                # was getting an error with some images, so this is a catch all fix
                if img.mode == 'RGBA':
                    img = img.convert('RGB')

                # apply data transformation for resnet use
                img = transform(img).unsqueeze(0)

                # run model to get prediction
                with torch.no_grad():
                    output = model(img)

                # get predicted class index
                _, predicted_idx = torch.max(output, 1)

                # add image path and its predicted class to tulip
                predicted_labels.append((file_path, class_labels.get(predicted_idx.item(),'index not found')))

    return predicted_labels



if __name__ == "__main__":


    # Set up argument parser
    parser = argparse.ArgumentParser(description='pass folder for image classifications')
    parser.add_argument('image_folder', type=str, help='folder path to image(s)')
    args = parser.parse_args()

    # Get all of the predicted labels
    predicted_labels = predict_images(args.image_folder)

    # Print the result
    # print(f"Predgicted Labels: {predicted_labels}")

    # Format results into a single graph
    num_images = len(predicted_labels)
    num_cols = 4
    num_rows = (num_images + num_cols - 1) // num_cols
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(15, 5 * num_rows))
    axes = axes.flatten()

    # plot each image/label pair into the grid
    for i, (filename, label) in enumerate(predicted_labels):
        img = Image.open(filename)
        axes[i].imshow(img)
        axes[i].set_title(label)
        axes[i].axis('off')

    # clean up any empty space
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')


    # for demo running on newton
    plt.savefig("demo.png")

    # otherwise
    # plt.show()