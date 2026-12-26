import torch
import torch.nn as nn
import torch.nn.functional as F


class FaceEmbeddingNet(nn.Module):

    def __init__(self, embedding_size=128):

        super(FaceEmbeddingNet, self).__init__()

        # Convolutional feature extraction
        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Reduce spatial dimensions
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Generate embedding
        self.embedding_layer = nn.Linear(
            256,
            embedding_size
        )

    def forward(self, x):

        # Extract features
        x = self.features(x)

        # Global average pooling
        x = self.global_pool(x)

        # Flatten features
        x = torch.flatten(x, start_dim=1)

        # Generate embedding
        x = self.embedding_layer(x)

        # Normalize embedding
        x = F.normalize(x, p=2, dim=1)

        return x


# Test the model
if __name__ == "__main__":

    model = FaceEmbeddingNet(embedding_size=128)

    # Four sample RGB images
    sample_images = torch.randn(4, 3, 160, 160)

    embeddings = model(sample_images)

    print("MODEL TEST")
    print("----------------------")

    print("Input shape:", sample_images.shape)
    print("Output shape:", embeddings.shape)

    print("Embedding size:", embeddings.shape[1])

    # Check embedding normalization
    norms = torch.norm(embeddings, p=2, dim=1)

    print("Embedding norms:", norms)

    print("Model test successful!")