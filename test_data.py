from data_loader import load_data

images, labels, classes = load_data()

print("Images shape:", images.shape)
print("Number of classes:", len(classes))
print("Classes:", classes)