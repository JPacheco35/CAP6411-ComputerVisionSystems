import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from tqdm import tqdm
import matplotlib.pyplot as plt
from dataset import human_action_recognition_dataset
from model import DinoV2_HAR, DinoV2_HAR_NOFA

# transform data for training use
transform = (transforms.Compose
([
    # resize to 224x224 which is what resnet-18 uses
    transforms.Resize((224, 224)),

    # random data augmentations to prevent overfitting
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),

    # convert images to tensors and normalize
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
]))

# validation data transforms
val_transform = transforms.Compose([

    # resize to 224x224 which is what resnet-18 uses
    transforms.Resize((224, 224)),

    # convert images to tensors and normalize
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# get dataset and load it (see dataset.py)
train_dataset = human_action_recognition_dataset(train_path='data/train', test_path='data/test', subset='train',transform=transform)
test_dataset = human_action_recognition_dataset(train_path='data/train', test_path='data/test', subset='test',transform=val_transform)
train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, num_workers=4)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=4)

if __name__ == '__main__':

    # load empty model
    model = DinoV2_HAR(classifier_weights_path="")
    # model = DinoV2_HAR_NOFA(classifier_weights_path="")

    # freeze DinoV2 layers during training
    for param in model.feature_model.parameters():
        param.requires_grad = False

    # do not freeze classifier layer during training
    for param in model.classifier.parameters():
        param.requires_grad = True

    # train for 10 epochs (pretrained dinov2 converges pretty fast)
    num_epochs = 10
    # training params
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10, verbose=True)

    # load model
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)


    # log scores for each epoch to graph results later
    train_acc_scores = []
    train_loss_scores = []
    val_acc_scores = []
    val_loss_scores = []
    total_time = 0

    epoch = 0
    train_loss = 0

    progress_bar = tqdm(total=num_epochs, desc="Processing", unit="step")
    for epoch in range(num_epochs):

        start_time = time.time()

        # Update the progress bar by 1 step
        progress_bar.update(1)

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        # process each batch of training data
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            # set gradients to 0
            optimizer.zero_grad()

            # forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            # back propagate and optimize
            loss.backward()
            optimizer.step()

            # calc loss and accuracy stats for batch
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        # calc loss and accuracy stats for epoch
        train_loss = running_loss / len(train_loader.dataset)
        train_acc = 100 * correct / total

        # model evaluation portion
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():

            # process each batch of validation data
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, labels)

                # calc loss and accuracy for batch
                val_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        # calc loss and accuracy for validation dataset
        val_loss /= len(test_loader.dataset)
        val_acc = 100 * correct / total

        # log times
        epoch_time = time.time() - start_time
        total_time += epoch_time

        # log epoch results
        print(
            f'Epoch [{epoch + 1}/{num_epochs}], Training Loss: {train_loss:.4f}, Training Accuracy: {train_acc:.2f}%, Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_acc:.2f}%, Time: {epoch_time:.2f}s')

        # store data from epoch
        train_acc_scores.append(train_acc)
        train_loss_scores.append(train_loss)
        val_acc_scores.append(val_acc)
        val_loss_scores.append(val_loss)

        # Step the scheduler if being used
        scheduler.step(val_loss)

    # POST-TRAINING CODE

    # log epoch results
    print(f'Total Training Time: {total_time:.2f}s')

    # graph the losses
    plt.plot(train_loss_scores, label='training', color='b', marker='o')
    plt.plot(val_loss_scores, label='validation', color='r', marker='o')
    plt.title('Average Loss over Time')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    # plt.show()
    plt.savefig('loss_data.png')
    plt.close()

    # graph the accuracy
    plt.plot(train_acc_scores, label='training', color='b', marker='o')
    plt.plot(val_acc_scores, label='validation', color='r', marker='o')
    plt.title('Accuracy over Time')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    # plt.show()
    plt.savefig('acc_data.png')
    plt.close()

    # save model weights after training
    torch.save({
        'classifier_state_dict': model.classifier.state_dict(),
        'class_name_ids': train_dataset.classes_name_ids,
    }, 'dinoV2_finetuned_FA_har.pth')