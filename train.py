import tensorflow as tf
import matplotlib.pyplot as plt
from gan_model import build_generator, build_discriminator, LATENT_DIM
from data_loader import load_data

EPOCHS = 50   # reduced for faster testing
BATCH_SIZE = 32

# Load data
images, _, _ = load_data()
dataset = tf.data.Dataset.from_tensor_slices(images).batch(BATCH_SIZE)

# Models
generator = build_generator()
discriminator = build_discriminator()

discriminator.compile(optimizer='adam', loss='binary_crossentropy')

# GAN model
discriminator.trainable = False
gan_input = tf.keras.Input(shape=(LATENT_DIM,))
fake_image = generator(gan_input)
gan_output = discriminator(fake_image)
gan = tf.keras.Model(gan_input, gan_output)
gan.compile(optimizer='adam', loss='binary_crossentropy')


# Function to generate & display images
def show_generated_image(epoch):
    noise = tf.random.normal([1, LATENT_DIM])
    generated = generator(noise, training=False)

    # Rescale image (if using tanh)
    generated = (generated + 1) / 2

    plt.imshow(generated[0])
    plt.title(f"Epoch {epoch}")
    plt.axis('off')
    plt.show()

    # Optional: Save image
    plt.imsave(f"generated_epoch_{epoch}.png", generated[0])


# Training
for epoch in range(EPOCHS):
    for real_images in dataset:
        noise = tf.random.normal([BATCH_SIZE, LATENT_DIM])
        fake_images = generator(noise)

        # Train Discriminator
        discriminator.trainable = True
        discriminator.train_on_batch(real_images, tf.ones((len(real_images), 1)))
        discriminator.train_on_batch(fake_images, tf.zeros((BATCH_SIZE, 1)))

        # Train Generator via GAN
        discriminator.trainable = False
        noise = tf.random.normal([BATCH_SIZE, LATENT_DIM])
        gan.train_on_batch(noise, tf.ones((BATCH_SIZE, 1)))

    print(f"Epoch {epoch+1} completed")

    # Show image every 10 epochs
    if (epoch + 1) % 10 == 0:
        show_generated_image(epoch + 1)


# Final output
print("Training completed! Generating final image...")
show_generated_image("Final")